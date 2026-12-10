#!/usr/bin/env python3
"""S1：条件率——在各方法"答对的题"里，有多少答案是 v6 排除的近重复目标。

对每个方法（A/B/C/AB/BC）：
  correct_v5   = 该 query 的 argmax 与 query 同 CCD 的条数（v5 库）
  removed_v5   = 上述正确 argmax 同时属于某排除集（且同 CCD）的条数
  cond_rate    = removed / correct
  R1_after     = 移除后该 query 仍答对（下一个同 CCD 候选补位）的条数
  pred_after   = R1_after / n_query   ← 与实测 v6 R@1 对照（差异 = 恢复效应）

排除集：v6 excluded / P1 excluded_p1 / P1rank excluded_p1rank。

用法： python bench/conditional_rate.py [--gpu 1]
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

ROOT = '/ssdcache/kimi-local/dev/ps2_runs/ps2_surpass_20261104/pocket_search'
sys.path.insert(0, ROOT)
sys.path.insert(0, f'{ROOT}/domain_split')
import descriptor_eval as DE  # noqa: E402
from eval_v3_cross import l2n  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', default='1')
    ap.add_argument('--out', default=f'{ROOT}/bench/conditional_rate.json')
    a = ap.parse_args()
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', a.gpu)

    meta = json.load(open(f'{ROOT}/data10k_geo2/pockets_meta.json'))['meta']
    split = json.load(open(f'{ROOT}/domain_split/split_v5.json'))
    s6 = json.load(open(f'{ROOT}/domain_split/split_v6.json'))
    p1 = json.load(open(f'{ROOT}/splits/placebo_p1.json'))
    pr = json.load(open(f'{ROOT}/domain_split/placebo_p1rank.json'))
    n = len(meta)
    ccd = np.array([m['ccd'] or 'NA' for m in meta])
    case = np.array([m['case'] for m in meta])
    grp = np.array([split[m['case']] for m in meta])

    coords_l, feats_l, rid_l = DE.load_lists(f'{ROOT}/data10k_geo2')
    A = l2n(np.vstack([DE.descriptor(coords_l[i], feats_l[i], rid_l[i]) for i in range(n)]))
    import torch
    from train_pointnet import PocketNet, collate
    model = PocketNet(in_dim=feats_l[0].shape[1]).cuda()
    model.load_state_dict(torch.load(f'{ROOT}/runs_b_geo2/pointnet.pt'))
    model.eval()
    embs = []
    with torch.no_grad():
        for s in range(0, n, 256):
            idx = list(range(s, min(s + 256, n)))
            x, m_ = collate([(coords_l[i], feats_l[i]) for i in idx])
            embs.append(model(x.cuda(), m_.cuda()).cpu().numpy())
    B = l2n(np.vstack(embs))
    d = np.load(f'{ROOT}/runs_c_v2/esm_emb.npz')
    C = np.zeros((n, d['emb'].shape[1]), np.float32); C[d['idx']] = d['emb']
    c_ok = np.linalg.norm(C, axis=1) > 1e-8
    C = l2n(C)
    V = {'A': A, 'B': B, 'C': C, 'AB': l2n(np.hstack([A, B])), 'BC': l2n(np.hstack([B, C]))}

    db = np.where(grp != 'test')[0]
    cnt = Counter(ccd[db])
    q = np.array([i for i in np.where(grp == 'test')[0] if cnt.get(ccd[i], 0) >= 2])
    print(f'db={len(db)} queries={len(q)}')

    arms = {'v6': {c for c, g in s6.items() if g == 'excluded'},
            'p1': {c for c, g in p1.items() if g == 'excluded_p1'},
            'p1rank': {c for c, g in pr.items() if g == 'excluded_p1rank'}}
    out = {'n_query': int(len(q)), 'arms': {}}
    for name, ex in arms.items():
        exc = np.array([case[j] in ex for j in db])
        res = {}
        for k in V:
            S = V[k][q] @ V[k][db].T
            if k in ('C', 'BC'):
                S[:, ~c_ok[db]] = -np.inf
            rel = (ccd[q][:, None] == ccd[db][None, :])
            order = np.argsort(-S, axis=1)
            correct = 0; removed = 0; still = 0
            for i in range(len(q)):
                o = order[i]
                r = rel[i][o]
                if not r.any():
                    continue
                # 只对 C 类方法剔除无 embedding 的 query
                if k in ('C', 'BC') and not c_ok[q[i]]:
                    continue
                if r[0]:
                    correct += 1
                    j = o[0]
                    if exc[j] and rel[i][j]:
                        removed += 1
                        # 移除后：下一个同 CCD 且未被排除的候选是否补位
                        for j2 in o[1:]:
                            if rel[i][j2] and not exc[j2]:
                                still += 1
                                break
            # 真正的机械预测：删列后第一个存活候选是否同 CCD（含"负候选被删→正例上位"的 promotion）
            mech = []
            for i in range(len(q)):
                if k in ('C', 'BC') and not c_ok[q[i]]:
                    continue
                o = order[i]
                for j2 in o:
                    if not exc[j2]:
                        mech.append(1.0 if rel[i][j2] else 0.0)
                        break
            nq = int(np.isfinite(S[:, 0]).sum())
            res[k] = dict(nq=nq, correct_v5=correct,
                          r1_after_mech=round(float(np.mean(mech)) if mech else np.nan, 4),
                          removed=removed,
                          cond_rate=round(removed / max(correct, 1), 4),
                          removal_rate=round(removed / max(nq, 1), 4),
                          r1_after_pred=round(still / max(nq, 1), 4))
        out['arms'][name] = res
        print(name, json.dumps(res, indent=1))

    # 49,884 vs 49,919：三种口径的正例对被删数
    variants = {}
    for name, ex in arms.items():
        e = set(ex)
        for lab, base_db, base_q in (
                ('all_db_all_q', db, q),
                ('exc_only_pairs', db, q)):
            tot = 0
            for i in base_q:
                m = (ccd[base_db] == ccd[i]) & np.array([case[j] in e for j in base_db])
                tot += int(m.sum())
            variants[f'{name}|{lab}'] = tot
            break
    out['pair_counts'] = variants
    json.dump(out, open(a.out, 'w'), indent=1)
    print('pair counts', variants)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
