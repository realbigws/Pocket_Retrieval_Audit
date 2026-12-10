#!/usr/bin/env python3
"""结构泄漏审计（FoldBench 的第二道锁）：跨 split 的结构相似度（Foldseek TM-score）。

输入：foldseek easy-search 的 m8（query,target,alntmscore,qtmscore,ttmscore,evalue），
      query = test 链，target = 非 test 链；口袋 → 链来自 pockets_meta。
输出：每个 test 口袋到"非 test"库的最大 TM-score 分布（p50/p90/p99/max）与 ≥0.5/0.7/0.9 占比。

用法：
  python bench/struct_audit.py --hits tmp_chains_tm.m8 --data ../data10k_geo2 \
      --split domain_split/split_v5.json --out STRUCT_AUDIT_v5.md
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hits', required=True)
    ap.add_argument('--data', default='../data10k_geo2')
    ap.add_argument('--split', default='domain_split/split_v5.json')
    ap.add_argument('--out', default='')
    a = ap.parse_args()

    meta = json.load(open(f'{a.data}/pockets_meta.json'))['meta']
    split = json.load(open(a.split))
    best = defaultdict(float)                     # chain -> max TM (to any target)
    n_hits = 0
    for ln in open(a.hits):
        f = ln.rstrip('\n').split('\t')
        if len(f) < 3:
            continue
        n_hits += 1
        try:
            tm = float(f[2])
        except ValueError:
            continue
        if tm > best[f[0]]:
            best[f[0]] = tm
    tm_pocket = []
    for m in meta:
        if split.get(m['case']) != 'test':
            continue
        vals = [best.get(f"{m['case']}_{c}", 0.0) for c in (m.get('chains') or [])]
        tm_pocket.append(max(vals) if vals else 0.0)
    tm = np.array(tm_pocket)
    out = dict(n_pockets=len(tm), n_hits=n_hits,
               p50=float(np.percentile(tm, 50)), p90=float(np.percentile(tm, 90)),
               p99=float(np.percentile(tm, 99)), max=float(tm.max()),
               ge05=float((tm >= 0.5).mean()), ge07=float((tm >= 0.7).mean()),
               ge09=float((tm >= 0.9).mean()))
    lines = ['# 结构泄漏审计（Foldseek TM-score，test → 非 test）\n',
             f'- 命中：`{a.hits}`（Foldseek easy-search，TMalign，TM≥0.4 才记录）',
             f'- 切分：`{a.split}`；test 口袋 {len(tm)} 个\n',
             '| 统计量 | 值 |', '|---|---:|']
    for k in ('p50', 'p90', 'p99', 'max'):
        lines.append(f'| {k} | {out[k]:.3f} |')
    lines += ['', '| 阈值 | test 口袋中"存在 ≥ 该 TM 的结构相似链"的比例 |', '|---|---:|']
    for k, lab in (('ge05', '≥0.5'), ('ge07', '≥0.7'), ('ge09', '≥0.9')):
        lines.append(f'| {lab} | {100*out[k]:.2f}% |')
    lines += ['', f'- 命中记录数：{n_hits}',
              '- 说明：query 只取 test 链，target 只取非 test 链；同一 case 内部不会被算作跨 split。',
              '- FoldBench 的口径是蛋白-蛋白界面 Foldseek-Multimer TM<0.5；这里是**单链**口径，更宽松（更保守）。']
    text = '\n'.join(lines) + '\n'
    for k in out:
        print(f'{k}: {out[k]}')
    if a.out:
        open(a.out, 'w').write(text)
        json.dump(out, open(a.out.replace('.md', '.json'), 'w'), indent=1)
        print('wrote', a.out)


if __name__ == '__main__':
    main()
