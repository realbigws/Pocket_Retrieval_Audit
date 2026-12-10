#!/usr/bin/env python3
"""D2：口袋检索的显著性框架（分层零分布 → p 值 → E-value → FDR）。

现有工具给"裸分数"，阈值靠经验（APoc 0.4、PPS 厂商 0.46、PLINDER 启发式）。
但分数分布随**口袋大小**变化，而"随便也能撞到"的概率随**库规模**线性增长。
本脚本给三层校准：

  1. (query 残基数, target 残基数) 分层的经验零分布
  2. p = 层内经验生存概率（加一平滑，避免 p=0）
  3. E = N_lib × p；再对 query 做 BH-FDR

用法：python null_model.py [--null scores_null_v5.tsv] [--rerank scores_v5.tsv]
"""
import argparse
from collections import defaultdict

import numpy as np

BINS = [(20, 30), (30, 45), (45, 70), (70, 10 ** 6)]


def read_null(path):
    rows = []
    for ln in open(path):
        f = ln.rstrip('\n').split('\t')
        try:                                    # tag qi ci same PPS Pval Jac RMSD SeqId qsize tsize
            rows.append((float(f[4]), int(f[9]), int(f[10])))
        except (ValueError, IndexError):
            continue
    return np.array(rows, dtype=float)


def read_rerank(path):
    rows = []
    for ln in open(path):
        f = ln.rstrip('\n').split('\t')
        try:                                    # rerank qi ci s same lu ll PPS ... qsize tsize
            rows.append((float(f[7]), int(f[12]), int(f[13]), int(f[4]), int(f[1])))
        except (ValueError, IndexError):
            continue
    return np.array(rows, dtype=float)


def binof(n):
    for i, (lo, hi) in enumerate(BINS):
        if lo <= n < hi:
            return i
    return len(BINS) - 1


def build_gumbel(null):
    """每层拟合 Gumbel 右尾（PPS 分数近似 Gumbel，与厂商一致）"""
    from scipy.stats import gumbel_r
    tab = defaultdict(list)
    for s, qn, tn in null:
        tab[(binof(int(qn)), binof(int(tn)))].append(s)
    out = {}
    for k, v in tab.items():
        v = np.array(v)
        if len(v) >= 200:
            loc, scale = gumbel_r.fit(v)
            out[k] = (loc, scale, len(v))
    # 全池回退
    loc, scale = gumbel_r.fit(null[:, 0])
    out['ALL'] = (loc, scale, len(null))
    return out


def pgumbel(tab, s, qn, tn):
    from scipy.stats import gumbel_r
    k = (binof(int(qn)), binof(int(tn)))
    loc, scale, _ = tab.get(k, tab['ALL'])
    return float(gumbel_r.sf(s, loc, scale))


def build_survival(null):
    tab = defaultdict(list)
    for s, qn, tn in null:
        tab[(binof(int(qn)), binof(int(tn)))].append(s)
    return {k: (np.sort(np.array(v))[::-1], len(v)) for k, v in tab.items()}


def pval(surv, s, qn, tn):
    k = (binof(int(qn)), binof(int(tn)))
    if k in surv:
        arr, n = surv[k]
    else:
        arr = np.sort(np.concatenate([a for a, _ in surv.values()]))[::-1]
        n = len(arr)
    c = int(np.searchsorted(-arr, -s, side='right'))
    return (c + 1) / (n + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--null', default='../pps/scores_null_v5.tsv')
    ap.add_argument('--rerank', default='../pps/scores_v5.tsv')
    ap.add_argument('--nlib', type=int, default=90276)
    a = ap.parse_args()

    null = read_null(a.null)
    rr = read_rerank(a.rerank)
    print(f'零分布 {len(null)} 对；重排 {len(rr)} 对；N_lib={a.nlib}')
    surv = build_survival(null)
    print('\n分层零分布（query 残基 bin / target 残基 bin）:')
    for k, (arr, n) in sorted(surv.items()):
        print(f'  {k}: n={n:6d}  p95={np.percentile(arr, 5):.3f}  '
              f'p99={np.percentile(arr, 1):.3f}  max={arr[0]:.3f}')

    print('\n[校准] 在零分布自身上，名义 α vs 实测:')
    pn = np.array([pval(surv, s, q, t) for s, q, t in null[:5000]])
    for al in (0.10, 0.05, 0.01):
        print(f'  α={al:.2f}: {np.mean(pn <= al):.3f}')

    print('\n[阈值] 零分布上的假阳率:')
    for thr in (0.46, 0.495, 0.55):
        print(f'  PPS > {thr}: {np.mean(null[:, 0] > thr):.4f}')

    tab = build_gumbel(null)
    print('\n[Gumbel 尾] 每层参数（loc/scale）:')
    for k, (loc, sc, n) in sorted(tab.items(), key=lambda x: str(x[0]))[:6]:
        print(f'  {k}: loc={loc:.3f} scale={sc:.3f} n={n}')
    pg = np.array([pgumbel(tab, s, q, t) for s, q, t, _, _ in rr])
    pv = np.array([pval(surv, s, q, t) for s, q, t, _, _ in rr])
    same = rr[:, 3].astype(int)
    ev = a.nlib * pv
    eg = a.nlib * pg
    print('\n[Gumbel] E-value 阈值 → 正例召回 / 负例假阳率:')
    for evt in (10, 1, 0.1, 0.01):
        sel = eg <= evt
        if sel.sum() == 0:
            print(f'    E<={evt}: 无')
            continue
        tpr = same[sel].mean()
        fpr = (1 - same[sel]).sum() / max((1 - same).sum(), 1)
        print(f'    E<={evt}: 召回 {tpr:.3f}  假阳 {fpr:.4f}  (n={int(sel.sum())})')
    print(f'\n[重排] 正对 {int(same.sum())} / 负对 {int((1 - same).sum())}')
    # 库规模校正的隐含阈值：p 使 N_lib*p = 10 / 1
    from scipy.stats import gumbel_r
    loc, sc, _ = tab['ALL']
    for evt in (10, 1, 0.1):
        target = evt / a.nlib
        x = gumbel_r.isf(target, loc, sc)
        print(f'  E<={evt} 对应的 PPS 阈值 ≈ {x:.3f}（N_lib={a.nlib}，全池 Gumbel）')
    byq = defaultdict(float)
    for pv_, qi in zip(pg, rr[:, 4].astype(int)):
        byq[qi] = min(byq.get(qi, 1.0), pv_)
    qs = np.array(sorted(byq.values()))
    m = len(qs)
    bh = qs * m / np.arange(1, m + 1)
    bh = np.minimum.accumulate(bh[::-1])[::-1]
    for fdr in (0.05, 0.10):
        k = int(np.searchsorted(bh, fdr, side='right'))
        print(f'  BH FDR<={fdr}: 显著 query {k}/{m} ({100*k/m:.1f}%)')


if __name__ == '__main__':
    main()
