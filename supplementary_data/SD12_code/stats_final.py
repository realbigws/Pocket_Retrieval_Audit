#!/usr/bin/env python3
"""审计统计三项：case 级 cluster bootstrap、跨设定多重性校正、逐项 n。

输入（全部是逐 query 数组，键 = (case, site)）：
  split     : split_v5_graded_split_perq.npz / sig/perq/v5_split_mask{0.7,0.5}_perq.npz /
              split_v6_bv6_graded_split_perq.npz
  crossunit : domain_split/split_v5_crossunit_perq.npz / sig/perq/v5_crossunit_chainclean_mask*_perq.npz /
              domain_split/split_v6_graded_crossunitchainclean_perq.npz
  crossfold : split_v5_graded_crossfold_perq.npz / sig/perq/v5_crossfold_mask*_perq.npz /
              split_v6_graded_crossfold_perq.npz

做法：每个 scope 以 v5 无掩码为基线，对 9 个非基线设定 × 5 方法 × 2 指标（R@1、AUC）
做逐 query 配对 Δ；按 **case** 重采样 2,000 次给 CI 与双侧 p；全部 90 个检验做 BH-FDR。
输出：sig/stats_final_20261207.json + .md
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIG = os.path.join(HERE, 'sig', 'perq')
DS = os.path.join(HERE, 'domain_split')
METHODS = ['A', 'B', 'C', 'AB', 'BC']
METRICS = ['R1', 'AUC']
NB = 2000
SEED = 0

SCOPES = {
    'split': {
        'v5': f'{DS}/split_v5_graded_split_perq.npz',
        'mask0.7': f'{SIG}/v5_split_mask0.7_perq.npz',
        'mask0.5': f'{SIG}/v5_split_mask0.5_perq.npz',
        'v6': f'{DS}/split_v6_bv6_graded_split_perq.npz',
    },
    'crossunit': {
        'v5': f'{DS}/split_v5_graded_crossunitchainclean_perq.npz',
        'mask0.7': f'{SIG}/v5_crossunit_chainclean_mask0.7_perq.npz',
        'mask0.5': f'{SIG}/v5_crossunit_chainclean_mask0.5_perq.npz',
        'v6': f'{DS}/split_v6_graded_crossunitchainclean_perq.npz',
    },
    'crossfold': {
        'v5': f'{DS}/split_v5_graded_crossfold_perq.npz',
        'mask0.7': f'{SIG}/v5_crossfold_mask0.7_perq.npz',
        'mask0.5': f'{SIG}/v5_crossfold_mask0.5_perq.npz',
        'v6': f'{DS}/split_v6_graded_crossfold_perq.npz',
    },
}


def load(path):
    d = np.load(path, allow_pickle=True)
    keys = [f'{c}|{s}' for c, s in zip(d['case'], d['site'].astype(int))]
    out = {'keys': keys, 'case': np.array([k.split('|')[0] for k in keys])}
    for m in METHODS:
        for met in METRICS:
            col = f'{m}_exact{met}' if f'{m}_exact{met}' in d else f'{m}_{met}'
            out[f'{m}|{met}'] = d[col]
    return out


def aligned(rows, idx):
    return {k: v[idx] for k, v in rows.items() if k not in ('keys', 'case')}


def main():
    import sys
    res = {}
    tests = []
    for scope, files in SCOPES.items():
        missing = [p for p in files.values() if not os.path.exists(p)]
        if missing:
            print(f'[{scope}] MISSING: {missing}')
            continue
        base = load(files['v5'])
        for setting, path in files.items():
            if setting == 'v5':
                continue
            cur = load(path)
            pos = {k: i for i, k in enumerate(cur['keys'])}
            keep = [i for i, k in enumerate(base['keys']) if k in pos]
            jdx = np.array([pos[base['keys'][i]] for i in keep])
            b = aligned(base, np.array(keep)); c = aligned(cur, jdx)
            cases = base['case'][np.array(keep)]
            uc = np.unique(cases)
            cidx = {u: np.where(cases == u)[0] for u in uc}
            for m in METHODS:
                for met in METRICS:
                    col = f'{m}|{met}'
                    if col not in b:
                        continue
                    d = c[col] - b[col]
                    ok = np.isfinite(d)
                    if ok.sum() < 50:
                        continue
                    point = float(d[ok].mean())
                    # per-case sums/counts -> vectorised cluster bootstrap
                    sums = np.array([np.nansum(d[cidx[u]]) for u in uc], float)
                    cnts = np.array([np.isfinite(d[cidx[u]]).sum() for u in uc], float)
                    rng = np.random.default_rng(SEED)
                    pick = rng.integers(0, len(uc), size=(NB, len(uc)))
                    num = sums[pick].sum(1); den = cnts[pick].sum(1)
                    bs = np.where(den > 0, num / np.maximum(den, 1), np.nan)
                    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
                    p = 2 * min(np.mean(bs <= 0), np.mean(bs >= 0))
                    tests.append(dict(scope=scope, setting=setting, method=m, metric=met,
                                      n=int(ok.sum()), n_case=int(len(uc)),
                                      delta=point, ci_lo=float(lo), ci_hi=float(hi),
                                      p=float(min(max(p, 1.0 / NB), 1.0))))
                    print(f'{scope:10}{setting:8}{m:4}{met:5} n={ok.sum():5d} '
                          f'd={point:+.3f} [{lo:+.3f},{hi:+.3f}] p={p:.2g}')
    # BH-FDR over the whole family (90 tests)
    tests.sort(key=lambda t: t['p'])
    k = len(tests)
    q = 1.0
    for rank, t in enumerate(sorted(tests, key=lambda t: t['p'], reverse=True)):
        idx = k - rank
        q = min(q, t['p'] * k / idx)
        t['q'] = min(q, 1.0)
    n_sig_raw = sum(t['p'] < 0.05 for t in tests)
    n_sig_bh = sum(t['q'] < 0.05 for t in tests)
    print(f'\nfamily size={k}; p<0.05: {n_sig_raw}; BH q<0.05: {n_sig_bh}')
    for t in tests:
        t['ci_lo'] = round(t['ci_lo'], 4); t['ci_hi'] = round(t['ci_hi'], 4)
        t['delta'] = round(t['delta'], 4); t['p'] = round(t['p'], 5); t['q'] = round(t['q'], 5)
    out = dict(family_size=k, n_p_05=n_sig_raw, n_bh_05=n_sig_bh, tests=tests)
    json.dump(out, open(f'{HERE}/sig/stats_final_20261207.json', 'w'), indent=1)

    with open(f'{HERE}/sig/stats_final_20261207.md', 'w') as f:
        f.write('# 审计统计三项（case 级 cluster bootstrap + BH-FDR + n）\n\n')
        f.write(f'族大小 = {k}（9 个非基线设定 × 5 方法 × 2 指标）；'
                f'p<0.05 的 {n_sig_raw} 个，BH q<0.05 的 **{n_sig_bh}** 个。\n\n')
        f.write('| scope | setting | method | metric | n | n_case | Δ | 95% CI | p | q(BH) |\n')
        f.write('|---|---|---|---|---:|---:|---:|---|---:|---:|\n')
        for t in sorted(tests, key=lambda t: (t['scope'], t['setting'], t['method'], t['metric'])):
            star = '**' if t['q'] < 0.05 else ''
            f.write(f"| {t['scope']} | {t['setting']} | {t['method']} | {t['metric']} | "
                    f"{t['n']} | {t['n_case']} | {star}{t['delta']:+.3f}{star} | "
                    f"[{t['ci_lo']:+.3f},{t['ci_hi']:+.3f}] | {t['p']:.3g} | {t['q']:.3g} |\n")
    print('wrote sig/stats_final_20261207.{json,md}')


if __name__ == '__main__':
    main()
