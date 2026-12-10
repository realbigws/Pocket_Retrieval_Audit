#!/usr/bin/env python3
"""相似度分层性能曲线（FoldBench Fig. 3F/4A 的对应物）。

对每个 query 口袋算"到检索库的最大结构相似度（Foldseek TM）"与"最大序列同一性"，
把 R@1 / AUC 按相似度分箱——用来显示"记忆效应"，也用来证明一份切分到底有多干净。

输入：
  --perq   eval_graded.py 产出的 `*_graded_split_perq.npz`（含 case/site/ccd/ok + 逐 query 指标）
  --tm     foldseek 命中表（query,target,alntmscore,...；query 是 test 链，target 是库链）
  --hits   mmseqs 命中表（query,target,identity,...），用于序列分层（可选）
  --data / --split / --meta 口径

用法：
  python bench/stratify.py --perq domain_split/split_v5_graded_split_perq.npz \
      --tm tmp_chains_tm.m8 --split domain_split/split_v5.json \
      --out STRATIFY_v5.md
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np


def load_tm_per_pocket(hits_path, meta, split):
    best = defaultdict(float)
    for ln in open(hits_path):
        f = ln.rstrip('\n').split('\t')
        if len(f) < 3:
            continue
        try:
            tm = float(f[2])
        except ValueError:
            continue
        if tm > best[f[0]]:
            best[f[0]] = tm
    out = {}
    for m in meta:
        key = (m['case'], m['site'])
        vals = [best.get(f"{m['case']}_{c}", 0.0) for c in (m.get('chains') or [])]
        out[key] = max(vals) if vals else 0.0
    return out


def load_id_per_pocket(hits_path, meta, split):
    by_q = defaultdict(list)
    if not os.path.exists(hits_path):
        return {}
    db_cases = {m['case'] for m in meta if split.get(m['case']) != 'test'}
    for ln in open(hits_path):
        f = ln.rstrip('\n').split('\t')
        if len(f) < 3:
            continue
        try:
            v = float(f[2])
        except ValueError:
            continue
        if f[1].split('|')[0] in db_cases:      # 只算"到库"的命中，排除同 case
            by_q[f[0]].append(v)
    out = {}
    for m in meta:
        vals = []
        for c in (m.get('chains') or []):
            vals.extend(by_q.get(f"{m['case']}|{c}", ()))
        out[(m['case'], m['site'])] = max(vals) if vals else 0.0
    return out


def report(rows, key, bins, methods, name):
    print(f'\n[{name}]')
    hdr = f'{"bin":>12}{"n":>6}' + ''.join(f'{m+".R@1":>9}{m+".AUC":>9}' for m in methods)
    print(hdr)
    out = []
    for lo, hi in bins:
        sub = [r for r in rows if lo <= r[key] < hi]
        if len(sub) < 10:
            print(f'{f"{lo:.2f}-{hi:.2f}":>12}{len(sub):6d}   (n<10，跳过)')
            continue
        line = f'{f"{lo:.2f}-{hi:.2f}":>12}{len(sub):6d}'
        rec = dict(lo=lo, hi=hi, n=len(sub))
        for m in methods:
            r1 = np.nanmean([r[f'{m}_exactR1'] for r in sub])
            au = np.nanmean([r[f'{m}_exactAUC'] for r in sub])
            line += f'{r1:9.3f}{au:9.3f}'
            rec[f'{m}_R1'] = float(r1)
            rec[f'{m}_AUC'] = float(au)
        print(line)
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--perq', required=True)
    ap.add_argument('--tm', required=True)
    ap.add_argument('--hits', default='/tmp/all02.tsv')
    ap.add_argument('--data', default='../data10k_geo2')
    ap.add_argument('--split', required=True)
    ap.add_argument('--out', default='')
    a = ap.parse_args()

    meta = json.load(open(f'{a.data}/pockets_meta.json'))['meta']
    split = json.load(open(a.split))
    z = np.load(a.perq, allow_pickle=True)
    cases, sites = list(z['case']), list(z['site'])
    tm = load_tm_per_pocket(a.tm, meta, split)
    ident = load_id_per_pocket(a.hits, meta, split)
    rows = []
    for i in range(len(cases)):
        k = (cases[i], int(sites[i]))
        d = dict(case=cases[i], site=int(sites[i]),
                 tm=tm.get(k, 0.0), ident=ident.get(k, 0.0))
        for kk in z.files:
            if kk.split('_')[0] in ('A', 'B', 'C', 'AB', 'BC'):
                d[kk] = float(z[kk][i])
        rows.append(d)
    methods = ['A', 'B', 'C', 'BC']
    tm_bins = [(0.0, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]
    id_bins = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]
    out = {'n': len(rows)}
    out['by_tm'] = report(rows, 'tm', tm_bins, methods, '按最大 TM 分箱')
    out['by_ident'] = report(rows, 'ident', id_bins, methods, '按最大序列同一性分箱')
    if a.out:
        lines = [f'# 相似度分层性能（{os.path.basename(a.perq)}）\n',
                 f'- query 口袋 {len(rows)} 个；TM 来自 `{a.tm}`；序列同一性来自 `{a.hits}`\n',
                 '## 按最大 TM（结构相似度）\n',
                 '| TM 区间 | n | ' + ' | '.join(f'{m} R@1 | {m} AUC' for m in methods) + ' |',
                 '|---|---:|' + '---:|' * (2 * len(methods))]
        for r in out['by_tm']:
            lines.append(f"| {r['lo']:.2f}-{r['hi']:.2f} | {r['n']} | " +
                         ' | '.join(f"{r[f'{m}_R1']:.3f} | {r[f'{m}_AUC']:.3f}" for m in methods) + ' |')
        lines += ['', '## 按最大序列同一性\n',
                  '| 同一性区间 | n | ' + ' | '.join(f'{m} R@1 | {m} AUC' for m in methods) + ' |',
                  '|---|---:|' + '---:|' * (2 * len(methods))]
        for r in out['by_ident']:
            lines.append(f"| {r['lo']:.2f}-{r['hi']:.2f} | {r['n']} | " +
                         ' | '.join(f"{r[f'{m}_R1']:.3f} | {r[f'{m}_AUC']:.3f}" for m in methods) + ' |')
        open(a.out, 'w').write('\n'.join(lines) + '\n')
        json.dump(out, open(a.out.replace('.md', '.json'), 'w'), indent=1)
        print('\nwrote', a.out)


if __name__ == '__main__':
    main()
