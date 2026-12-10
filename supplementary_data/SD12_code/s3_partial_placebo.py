#!/usr/bin/env python3
"""S3：部分 rank-matched 安慰剂（只删"非结构冗余的正确答案"）。

做法（逐口袋掩码，不是整 case 排除，避免污染）：
  1) v5 库下，取每个 query 的 C argmax；保留"同 CCD"者（C 答对的题）；
  2) 计算该 argmax 口袋与 query 的链级最大 TM；只保留 TM<0.5 的 → 集合 T（约 98 个）；
  3) 把 T 从库中逐口袋移除，重算 C/B/A/AB/BC 的 R@1 与 AUC；
  4) 同时给出"机械预测"：若每个失去 top-1 的 query 由下一个同 CCD 候选补位，则 R@1 应为多少；
  5) 污染检查：T 的其他 (query, target) 对里，有多少是同 CCD 且 TM≥0.7（若很多，说明这臂不纯）。

预注册判读：
  - 实测 ≈ 机械预测（±1 pt）→ "纯删答案"即可解释；
  - 实测明显低于预测（>2 pt）→ 结构冗余仍有独立贡献。

用法： python bench/s3_partial_placebo.py [--gpu 1]
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

ROOT = '/ssdcache/kimi-local/dev/ps2_runs/ps2_surpass_20261104/pocket_search'
sys.path.insert(0, ROOT)
sys.path.insert(0, f'{ROOT}/domain_split')
import descriptor_eval as DE  # noqa: E402
from eval_v3_cross import l2n  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', default='1')
    ap.add_argument('--tm-thr', type=float, default=0.5)
    ap.add_argument('--out', default=f'{ROOT}/bench/s3_partial_placebo.json')
    a = ap.parse_args()
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', a.gpu)

    meta = json.load(open(f'{ROOT}/data10k_geo2/pockets_meta.json'))['meta']
    split = json.load(open(f'{ROOT}/domain_split/split_v5.json'))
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

    tm = defaultdict(float)
    for ln in open(f'{ROOT}/tmp_chains_tm.m8'):
        f = ln.rstrip('\n').split('\t')
        if len(f) < 3:
            continue
        try:
            v = float(f[2])
        except ValueError:
            continue
        tm[(f[0], f[1])] = max(tm[(f[0], f[1])], v)

    def pair_tm(i, j):
        best = 0.0
        for c1 in (meta[i].get('chains') or []):
            for c2 in (meta[j].get('chains') or []):
                k1, k2 = f"{case[i]}_{c1}", f"{case[j]}_{c2}"
                best = max(best, tm.get((k1, k2), 0.0), tm.get((k2, k1), 0.0))
        return best

    S = {k: (V[k][q] @ V[k][db].T).astype(np.float32) for k in V}
    for k in ('C', 'BC'):
        S[k][:, ~c_ok[db]] = -np.inf
    rel = (ccd[q][:, None] == ccd[db][None, :])

    def r1_auc(Sk, rel_k, okq):
        r1 = np.full(len(q), np.nan); auc = np.full(len(q), np.nan)
        for i in range(len(q)):
            if not okq[i]:
                continue
            o = np.argsort(-Sk[i]); r = rel_k[i][o]
            if not r.any():
                continue
            r1[i] = 1.0 if r[0] else 0.0
            npos = int(r.sum()); nneg = len(r) - npos
            if npos and nneg:
                desc = np.where(r)[0] + 1; asc = len(r) - desc + 1
                auc[i] = (asc.sum() - npos * (npos + 1) / 2) / (npos * nneg)
        return r1, auc

    okC = c_ok[q]
    # 选 T：C 答对且与 query 的 TM < thr
    T = set(); qt = {}
    for i in range(len(q)):
        if not okC[i]:
            continue
        j = int(np.argmax(S['C'][i]))
        if S['C'][i, j] == -np.inf or not rel[i, j]:
            continue
        p = db[j]
        if pair_tm(q[i], p) < a.tm_thr:
            T.add(int(j)); qt[i] = int(j)
    print(f'T pockets={len(T)} queries={len(qt)}')

    keep = np.ones(len(db), bool); keep[list(T)] = False
    res = {}
    for k in V:
        okq = okC if k in ('C', 'BC') else np.ones(len(q), bool)
        base_r1, base_auc = r1_auc(S[k], rel, okq)
        kept_r1, kept_auc = r1_auc(S[k][:, keep], rel[:, keep], okq)
        # 机械预测：失去 top-1 的 query 若能由下一个同 CCD 补位
        pred = 0; pred_ok = 0
        for i, j in qt.items():
            o = np.argsort(-S[k][i]); r = rel[i][o]
            if not (okq[i] and r[0] and o[0] == j):
                continue
            pred_ok += 1
            for j2 in o[1:]:
                if keep[j2] and rel[i][j2]:
                    pred += 1
                    break
        base_correct = int(np.nansum(base_r1))
        res[k] = dict(
            R1_base=round(float(np.nanmean(base_r1)), 4),
            R1_after=round(float(np.nanmean(kept_r1)), 4),
            dR1=round(float(np.nanmean(kept_r1) - np.nanmean(base_r1)), 4),
            AUC_base=round(float(np.nanmean(base_auc)), 4),
            AUC_after=round(float(np.nanmean(kept_auc)), 4),
            top1_removed=pred_ok,
            pred_R1_after=round((base_correct - pred_ok + pred) / max(int(np.isfinite(base_r1).sum()), 1), 4),
            n=int(np.isfinite(base_r1).sum()),
        )
        print(k, res[k])

    # 污染：T 中每个 target 与其他 query 的关系
    contam = 0; contam_pairs = 0
    for i in range(len(q)):
        for j in T:
            if rel[i, j] and i not in qt:
                contam_pairs += 1
                if pair_tm(q[i], db[j]) >= 0.7:
                    contam += 1
    out = {'n_query': int(len(q)), 'T': len(T), 'queries_with_top1_removed': len(qt),
           'contamination': {'same_ccd_pairs_other_queries': contam_pairs,
                             'of_which_tm_ge_0.7': contam},
           'res': res}
    json.dump(out, open(a.out, 'w'), indent=1)
    print(json.dumps(out, indent=1)[:1200])


if __name__ == '__main__':
    main()
