#!/usr/bin/env python3
"""残留结构泄漏 → C 的 top-1 跌幅：真正的逐 query 剂量分析（回应审计）。

做法（同一 query 集内配对，避免"两个口径不同 query 集"的混杂）：
  1. 对每个 query 口袋，算"到 v5 库（非 test）的残留结构泄漏"
     = max{ TM | target 链与 query 链有命中, 且 target 口袋与 query 同 CCD }
  2. 按残留 TM 分箱（0–0.5 / 0.5–0.7 / 0.7–0.9 / ≥0.9）
  3. 在每个箱内，配对比较 C 在 v5 库与 v6 库的 R@1（v6−v5）
  4. 若跌幅随残留 TM 单调增大 → 这是**受控的剂量-反应**（同 query 集、同一模型 C）

用法：
  python bench/leak_dose.py --v5perq domain_split/split_v5_graded_split_perq.npz \
      --v6perq domain_split/split_v6_bv6_graded_split_perq.npz \
      --hits tmp_chains_tm.m8 --split domain_split/split_v5.json --data data10k_geo2 [--out ...]
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_perq(path):
    z = np.load(path, allow_pickle=True)
    out = {}
    for c, s in zip(z['case'], z['site']):
        out[(str(c), int(s))] = z
    # 返回原数组以便按 index 取值
    cases = [str(c) for c in z['case']]
    sites = [int(s) for s in z['site']]
    return z, cases, sites


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v5perq', required=True)
    ap.add_argument('--v6perq', required=True)
    ap.add_argument('--hits', default=f'{HERE}/tmp_chains_tm.m8')
    ap.add_argument('--split', default=f'{HERE}/domain_split/split_v5.json')
    ap.add_argument('--data', default=f'{HERE}/data10k_geo2')
    ap.add_argument('--method', default='C')
    ap.add_argument('--out', default='')
    a = ap.parse_args()

    meta = json.load(open(f'{a.data}/pockets_meta.json'))['meta']
    split = json.load(open(a.split))
    ccd = {(m['case'], m['site']): (m['ccd'] or 'NA') for m in meta}
    chains = {(m['case'], m['site']): (m.get('chains') or []) for m in meta}

    # chain -> 该链上的口袋 CCD 并集（只统计非 test 库）
    chain_ccd = defaultdict(set)
    for m in meta:
        if split.get(m['case']) == 'test':
            continue
        for c in (m.get('chains') or []):
            chain_ccd[f"{m['case']}_{c}"].add(m['ccd'] or 'NA')

    tm = defaultdict(list)
    for ln in open(a.hits):
        f = ln.rstrip('\n').split('\t')
        if len(f) < 3:
            continue
        try:
            v = float(f[2])
        except ValueError:
            continue
        tm[f[0]].append((f[1], v))

    def residual(case, site):
        q = ccd.get((case, site), 'NA')
        best = 0.0
        for ch in chains.get((case, site), []):
            for tgt, v in tm.get(f"{case}_{ch}", ()):
                if tccd := chain_ccd.get(tgt):
                    if q in tccd and v > best:
                        best = v
        return best

    z5, c5, s5 = load_perq(a.v5perq)
    z6, c6, s6 = load_perq(a.v6perq)
    idx6 = {(c, int(s)): i for i, (c, s) in enumerate(zip(c6, s6))}
    rows = []
    for i, (c, s) in enumerate(zip(c5, s5)):
        k = (c, int(s))
        if k not in idx6:
            continue
        j = idx6[k]
        r = dict(case=c, site=int(s), rtm=residual(c, int(s)))
        for meth in ('A', 'B', 'C', 'BC'):
            r[f'{meth}_5'] = float(z5[f'{meth}_exactR1'][i])
            r[f'{meth}_6'] = float(z6[f'{meth}_exactR1'][j])
        rows.append(r)
    print(f'common queries={len(rows)}')

    bins = [(0.0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01)]
    print(f'{"残留TM":>12}{"n":>6}{"C_v5":>8}{"C_v6":>8}{"ΔC":>8}{"B_v5":>8}{"B_v6":>8}{"ΔB":>8}')
    out = []
    for lo, hi in bins:
        sub = [r for r in rows if lo <= r['rtm'] < hi]
        if len(sub) < 10:
            print(f'{f"{lo:.1f}-{hi:.1f}":>12}{len(sub):6d}  (n<10)')
            continue
        c5_ = np.nanmean([r['C_5'] for r in sub]); c6_ = np.nanmean([r['C_6'] for r in sub])
        b5_ = np.nanmean([r['B_5'] for r in sub]); b6_ = np.nanmean([r['B_6'] for r in sub])
        print(f'{f"{lo:.1f}-{hi:.1f}":>12}{len(sub):6d}{c5_:8.3f}{c6_:8.3f}{c6_-c5_:+8.3f}'
              f'{b5_:8.3f}{b6_:8.3f}{b6_-b5_:+8.3f}')
        out.append(dict(lo=lo, hi=hi, n=len(sub), C5=c5_, C6=c6_, dC=c6_ - c5_, B5=b5_, B6=b6_, dB=b6_ - b5_))

    # 连续相关：残留 TM 与 C 的配对跌幅
    x = np.array([r['rtm'] for r in rows])
    d = np.array([r['C_6'] - r['C_5'] for r in rows])
    m = np.isfinite(d)
    if m.sum() > 10:
        from scipy.stats import spearmanr
        rho = spearmanr(x[m], d[m]).correlation
        print(f'\nSpearman(残留 TM, ΔC) = {rho:.3f}（n={int(m.sum())}）')
        out_rho = float(rho)
    else:
        out_rho = None
    if a.out:
        json.dump({'rows': len(rows), 'bins': out, 'spearman': out_rho}, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
