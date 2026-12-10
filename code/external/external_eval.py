#!/usr/bin/env python3
"""通用外部打分器评测：把任意"固定 pair 列表 + 分数"放到 v5/v6 两道控制下。

用法：
  python pps/external_eval.py --scores tm/scores_tm_v5.tsv --name TM --tag tmalign

scores 文件格式：<7 个 tag 字段>\t<score>，tag = ('rerank', q_idx, t_idx, sim, 0,0,0)，
与 pps/scores_v5.tsv 一致（PPS 分数在列 7）。q/t 为 data10k_geo2/pockets_meta.json 的下标。
输出：v5/v6 的 R@1/AUC/n，以及配对 bootstrap（2,000 次）的 Δ CI；同表含 A/B/C/BC 对照。
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'domain_split'))
import descriptor_eval as DE                      # noqa: E402


def l2n(V):
    return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-8)


def per_query(S_list, rel_list):
    r1, auc = [], []
    for S, rel in zip(S_list, rel_list):
        if not rel.any():
            r1.append(np.nan); auc.append(np.nan); continue
        order = np.argsort(-S)
        r = rel[order]
        r1.append(1.0 if r[0] else 0.0)
        npos = int(rel.sum()); nneg = len(rel) - npos
        if npos and nneg:
            desc = np.where(r)[0] + 1
            asc = len(r) - desc + 1
            auc.append(float((asc.sum() - npos * (npos + 1) / 2) / (npos * nneg)))
        else:
            auc.append(np.nan)
    return np.array(r1), np.array(auc)


def boot_ci(d, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = d[np.isfinite(d)]
    if len(d) < 10:
        return (np.nan, np.nan)
    b = [np.mean(rng.choice(d, len(d))) for _ in range(n)]
    return (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    tag = a.tag or a.name.lower()

    meta = json.load(open(f'{HERE}/data10k_geo2/pockets_meta.json'))['meta']
    s6 = json.load(open(f'{HERE}/domain_split/split_v6.json'))
    excl = {c for c, g in s6.items() if g == 'excluded'}
    ccd = [m['ccd'] or 'NA' for m in meta]
    case = [m['case'] for m in meta]

    ext = {}
    for ln in open(a.scores):
        f = ln.rstrip('\n').split('\t')
        if len(f) < 8:
            continue
        try:
            q, t, v = int(f[1]), int(f[2]), float(f[7])
        except ValueError:
            continue
        ext[(q, t)] = v
    by_q = defaultdict(list)
    for (q, t) in ext:
        by_q[q].append(t)
    qs = sorted(by_q)
    print(f'{a.name} pairs={len(ext)} queries={len(qs)} candidates/query≈{len(ext)/len(qs):.1f}')

    coords_l, feats_l, rid_l = DE.load_lists(f'{HERE}/data10k_geo2')
    n = len(meta)
    A = l2n(np.vstack([DE.descriptor(coords_l[i], feats_l[i], rid_l[i]) for i in range(n)]))
    import torch
    from train_pointnet import PocketNet, collate
    model = PocketNet(in_dim=feats_l[0].shape[1]).cuda()
    model.load_state_dict(torch.load(f'{HERE}/runs_b_geo2v6/pointnet.pt'))
    model.eval()
    emb = []
    with torch.no_grad():
        for s in range(0, n, 256):
            idx = list(range(s, min(s + 256, n)))
            x, m_ = collate([(coords_l[i], feats_l[i]) for i in idx])
            emb.append(model(x.cuda(), m_.cuda()).cpu().numpy())
    B = l2n(np.vstack(emb))
    d = np.load(f'{HERE}/runs_c_v2/esm_emb.npz')
    C = np.zeros((n, d['emb'].shape[1]), np.float32); C[d['idx']] = d['emb']
    cok = np.linalg.norm(C, axis=1) > 1e-8
    C = l2n(C)
    V = {a.name: None, 'A': A, 'B': B, 'C': C,
         'AB': l2n(np.hstack([A, B])), 'BC': l2n(np.hstack([B, C]))}

    def eval_lib(drop):
        out, per = {}, {}
        for name, M in V.items():
            r1s, aucs = [], []
            for q in qs:
                ts = by_q[q]
                if drop:
                    ts = [t for t in ts if case[t] not in excl]
                if len(ts) < 2:
                    r1s.append(np.nan); aucs.append(np.nan); continue
                if name == a.name:
                    S = np.array([ext[(q, t)] for t in ts])
                else:
                    if name in ('C', 'BC') and not cok[q]:
                        r1s.append(np.nan); aucs.append(np.nan); continue
                    S = M[q] @ M[ts].T
                rel = np.array([ccd[q] == ccd[t] for t in ts])
                r1, au = per_query([S], [rel])
                r1s.append(r1[0]); aucs.append(au[0])
            out[name] = (np.nanmean(r1s), np.nanmean(aucs), int(np.isfinite(aucs).sum()))
            per[name] = (np.array(r1s), np.array(aucs))
        return out, per

    v5, p5 = eval_lib(False)
    v6, p6 = eval_lib(True)
    print(f'{"method":8}{"v5 R@1":>8}{"v6 R@1":>8}{"dR@1":>8}{"[CI]":>18}'
          f'{"v5 AUC":>8}{"v6 AUC":>8}{"dAUC":>8}{"[CI]":>18}{"n":>6}')
    res = {}
    for k in V:
        a5, b6 = v5[k], v6[k]
        m = np.isfinite(p5[k][0]) & np.isfinite(p6[k][0])
        if m.sum() == 0:
            continue
        cr = boot_ci(p6[k][0][m] - p5[k][0][m]); ca = boot_ci(p6[k][1][m] - p5[k][1][m])
        a5 = (float(p5[k][0][m].mean()), float(p5[k][1][m].mean()), int(m.sum()))
        b6 = (float(p6[k][0][m].mean()), float(p6[k][1][m].mean()), int(m.sum()))
        print(f'{k:8}{a5[0]:8.3f}{b6[0]:8.3f}{b6[0]-a5[0]:+8.3f}'
              f'  [{cr[0]:+.3f},{cr[1]:+.3f}]{a5[1]:8.3f}{b6[1]:8.3f}{b6[1]-a5[1]:+8.3f}'
              f'  [{ca[0]:+.3f},{ca[1]:+.3f}]{b6[2]:6d}')
        res[k] = {'v5': a5, 'v6': b6, 'dR1_ci': cr, 'dAUC_ci': ca}
    json.dump({'scores': a.scores, 'n_pairs': len(ext), 'n_queries': len(qs), 'res': res},
              open(f'{HERE}/pps/external_eval_{tag}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
