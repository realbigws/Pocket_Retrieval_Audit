#!/usr/bin/env python3
"""P1c 完整版：ESM-2 预训练成员判定（UniRef50 2011_04 superset 代理）与分层。

三步：
  fasta    从 residue_map 生成 C 用到的链 FASTA（id = <case>_<chain>）
  classify 解析 mmseqs convertalis 的 m8，判定 strict / loose 成员
  strat    把成员判定并回逐 query 指标（v5/v6），按成员/非成员重做 P1c 分层

成员口径（跑之前写死）：
  strict: fident >= 0.99 且 qcov = alnlen/qlen >= 0.90
  loose : fident >= 0.90 且 qcov >= 0.80
（UniRef50 用当前版本：它是 2021_04 的超集；判定为"见过"的口径偏松 → 对检测记忆通道是保守方向。）

用法：
  python bench/esm_membership.py fasta --out refs/chains_c.fasta
  mmseqs createdb refs/chains_c.fasta refs/chainsDB
  mmseqs search refs/chainsDB refs/uref50DB refs/hits refs/tmp -s 7.5 --max-seqs 10 -e 1e-3 --threads 64
  mmseqs convertalis refs/chainsDB refs/uref50DB refs/hits refs/hits.m8 \
     --format-output query,target,fident,alnlen,qlen,tlen,evalue,bits
  python bench/esm_membership.py classify --m8 refs/hits.m8 --out bench/esm_membership.json
  python bench/esm_membership.py strat --membership bench/esm_membership.json
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = '/ssdcache/kimi-local/dev/ps2_runs/ps2_surpass_20261104/pocket_search'
DS = '/ssdcache/kimi-local/dev/work/ps2_dataset_v2_polymer/train'
AA3 = {'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q', 'GLU': 'E',
       'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F',
       'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V', 'MSE': 'M',
       'SEC': 'U', 'PYL': 'O'}


def do_fasta(a):
    meta = json.load(open(f'{ROOT}/data10k_geo2/pockets_meta.json'))['meta']
    need = set()
    for m in meta:
        for c in (m.get('chains') or []):
            need.add((m['case'], c))
    cases = sorted({c for c, _ in need})
    seen = set(); n = 0
    with open(a.out, 'w') as fo:
        for case in cases:
            try:
                rows = open(f'{DS}/{case}.residue_map.csv').read().splitlines()[1:]
            except FileNotFoundError:
                continue
            ch = defaultdict(list)
            for row in rows:
                f = row.split(',')
                if len(f) < 4:
                    continue
                ch[f[0]].append(AA3.get(f[3].strip(), 'X'))
            for c, v in ch.items():
                if (case, c) not in need or not v:
                    continue
                key = f'{case}_{c}'
                if key in seen:
                    continue
                s = ''.join(v)[:1022]
                if len(s) < 20:
                    continue
                fo.write(f'>{key}\n{s}\n')
                seen.add(key); n += 1
    print(f'wrote {a.out} chains={n}')


def do_classify(a):
    best = {}
    for ln in open(a.m8):
        f = ln.rstrip('\n').split('\t')
        if len(f) < 8:
            continue
        q, t = f[0], f[1]
        try:
            ident, aln, qlen = float(f[2]), int(f[3]), int(f[4])
            bits = float(f[7])
        except ValueError:
            continue
        if qlen <= 0:
            continue
        rec = dict(target=t, ident=ident, alnlen=aln, qlen=qlen, bits=bits,
                   qcov=aln / qlen)
        if q not in best or bits > best[q]['bits']:
            best[q] = rec
    out = {}
    for q, r in best.items():
        out[q] = dict(target=r['target'], ident=round(r['ident'], 4),
                      qcov=round(r['qcov'], 4), bits=round(r['bits'], 1),
                      strict=bool(r['ident'] >= 0.99 and r['qcov'] >= 0.90),
                      loose=bool(r['ident'] >= 0.90 and r['qcov'] >= 0.80))
    if a.out:
        json.dump(out, open(a.out, 'w'))
    n = len(out)
    ns = sum(v['strict'] for v in out.values()); nl = sum(v['loose'] for v in out.values())
    print(f'chains with hits={n} strict={ns} ({ns/max(n,1):.1%}) loose={nl} ({nl/max(n,1):.1%})')


def do_strat(a):
    mem = json.load(open(a.membership))
    meta = json.load(open(f'{ROOT}/data10k_geo2/pockets_meta.json'))['meta']

    def pocket(m, key):
        vs = [mem[f"{m['case']}_{c}"][key] for c in (m.get('chains') or [])
              if f"{m['case']}_{c}" in mem]
        if not vs:
            return None
        return any(vs) if a.rule == 'any' else all(vs)
    M = {k: np.array([pocket(m, k) if pocket(m, k) is not None else np.nan for m in meta], float)
         for k in ('strict', 'loose')}

    def load(f):
        d = np.load(f, allow_pickle=True)
        return d
    v5 = load(f'{ROOT}/domain_split/split_v5_graded_split_perq.npz')
    v6 = load(f'{ROOT}/domain_split/split_v6_bv6_graded_split_perq.npz')
    k5 = [f'{c}|{s}' for c, s in zip(v5['case'], v5['site'])]
    k6 = [f'{c}|{s}' for c, s in zip(v6['case'], v6['site'])]
    p6 = {k: i for i, k in enumerate(k6)}
    keep = [i for i, k in enumerate(k5) if k in p6]
    j5 = np.array(keep); j6 = np.array([p6[k5[i]] for i in keep])
    # map perq rows -> meta index
    key2idx = {(m['case'], int(m['site'])): i for i, m in enumerate(meta)}
    qi = np.array([key2idx[(c, int(s))] for c, s in zip(v5['case'][j5], v5['site'][j5])])

    out = {}
    for k in ('strict', 'loose'):
        msk = M[k][qi]
        res = {}
        for lab, sel in (('members', msk == 1), ('non-members', msk == 0), ('unknown', ~np.isfinite(msk))):
            if sel.sum() < 20:
                continue
            res[lab] = dict(
                n=int(sel.sum()),
                C_v5=float(np.nanmean(v5['C_exactR1'][j5][sel])),
                C_v6=float(np.nanmean(v6['C_exactR1'][j6][sel])),
                dC=float(np.nanmean(v6['C_exactR1'][j6][sel] - v5['C_exactR1'][j5][sel])),
                B_v5=float(np.nanmean(v5['B_exactR1'][j5][sel])),
                B_v6=float(np.nanmean(v6['B_exactR1'][j6][sel])),
                C_AUC=float(np.nanmean(v5['C_exactAUC'][j5][sel])),
            )
        out[k] = res
    json.dump(out, open(f'{ROOT}/bench/esm_membership_strat.json', 'w'), indent=1)
    with open(f'{ROOT}/bench/esm_membership_strat.md', 'w') as f:
        f.write('# P1c：UniRef50 成员分层（R@1）\n\n')
        for k in out:
            f.write(f'## {k}\n\n| 组 | n | C v5 | C v6 | ΔC | B v5 | B v6 |\n|---|---:|---:|---:|---:|---:|---:|\n')
            for lab, r in out[k].items():
                f.write(f"| {lab} | {r['n']} | {r['C_v5']:.3f} | {r['C_v6']:.3f} | {r['dC']:+.3f} | "
                        f"{r['B_v5']:.3f} | {r['B_v6']:.3f} |\n")
            f.write('\n')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['fasta', 'classify', 'strat'])
    ap.add_argument('--out', default='')
    ap.add_argument('--m8', default='')
    ap.add_argument('--membership', default=f'{ROOT}/bench/esm_membership.json')
    ap.add_argument('--rule', default='any', choices=['any', 'all'])
    a = ap.parse_args()
    {'fasta': do_fasta, 'classify': do_classify, 'strat': do_strat}[a.cmd](a)
