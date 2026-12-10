#!/usr/bin/env python3
"""逐 query 结构掩码：只删"该 query 的 TM≥thr 且同 CCD"的候选（不做全局 case 排除）。

回应审计意见 ③ / 4.2：全局 case 排除是 over-approximation（会删掉"结构相似但配体不同"的 case，
也会删掉对其他 query 合法的正例）。这里改为与 mm 掩码同构的**逐 query 掩码**：
对 query q 的每个候选 pocket d，若 ccd(q)=ccd(d) 且 ∃ 链对 (c_q, c_d) 有 TM≥thr，则 mask 掉。

输出：A/B/C 在 v5 库 + 逐 query 掩码下的 R@1/R@10/mAP/AUC，以及与无掩码/v6 全局排除的对照。

用法：
  python bench/eval_struct_mask.py --data ../data10k_geo2 --split domain_split/split_v5.json \
      --tm tmp_chains_tm.m8 --b ../runs_b_geo2v6 --thr 0.5
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'domain_split'))
import descriptor_eval as DE                                    # noqa: E402
from eval_v3_cross import rank_metrics, sparse_overlap          # noqa: E402


def l2n(V):
    return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=f'{HERE}/data10k_geo2')
    ap.add_argument('--split', default=f'{HERE}/domain_split/split_v5.json')
    ap.add_argument('--tm', default=f'{HERE}/tmp_chains_tm.m8')
    ap.add_argument('--b', default=f'{HERE}/runs_b_geo2v6')
    ap.add_argument('--c', default=f'{HERE}/runs_c_v2')
    ap.add_argument('--thr', type=float, default=0.5)
    ap.add_argument('--mode', default='split', choices=['split', 'crossunit+chainclean', 'crossfold'])
    ap.add_argument('--units', default=f'{HERE}/domain_split/pocket_domain_units.json')
    ap.add_argument('--c-trunc', type=float, default=0.8)
    ap.add_argument('--gpu', default='1')
    ap.add_argument('--out', default='', help='save per-query npz here')
    a = ap.parse_args()
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', a.gpu)

    coords_l, feats_l, rid_l = DE.load_lists(a.data)
    meta = json.load(open(f'{a.data}/pockets_meta.json'))['meta']
    split = json.load(open(a.split))
    n = len(meta)
    ccd = np.array([m['ccd'] or 'NA' for m in meta])
    grp = np.array([split[m['case']] for m in meta])

    A = l2n(np.vstack([DE.descriptor(coords_l[i], feats_l[i], rid_l[i]) for i in range(n)]))
    import torch
    from train_pointnet import PocketNet, collate
    model = PocketNet(in_dim=feats_l[0].shape[1]).cuda()
    model.load_state_dict(torch.load(f'{a.b}/pointnet.pt'))
    model.eval()
    embs = []
    with torch.no_grad():
        for s in range(0, n, 256):
            idx = list(range(s, min(s + 256, n)))
            x, m_ = collate([(coords_l[i], feats_l[i]) for i in idx])
            embs.append(model(x.cuda(), m_.cuda()).cpu().numpy())
    B = l2n(np.vstack(embs))
    d = np.load(f'{a.c}/esm_emb.npz')
    C = np.zeros((n, d['emb'].shape[1]), np.float32)
    C[d['idx']] = d['emb']
    c_ok = np.linalg.norm(C, axis=1) > 1e-8
    try:
        tr = json.load(open(f'{HERE}/pockets_c_trunc.json'))
        frac = np.ones(n, np.float32)
        for k, v in tr.items():
            frac[int(k)] = v['frac']
        c_ok &= frac >= a.c_trunc
    except FileNotFoundError:
        pass
    C = l2n(C)

    db = np.where(grp != 'test')[0]
    cnt = Counter(ccd[db])
    q = np.array([i for i in np.where(grp == 'test')[0] if cnt.get(ccd[i], 0) >= 2])
    print(f'db={len(db)} queries={len(q)} thr={a.thr}')

    # chain -> db pocket indices
    chain2p = defaultdict(list)
    for j in db:
        for c in (meta[j].get('chains') or []):
            chain2p[f"{meta[j]['case']}_{c}"].append(j)
    # TM lookup
    tm = {}
    for ln in open(a.tm):
        f = ln.rstrip('\n').split('\t')
        if len(f) < 3:
            continue
        try:
            v = float(f[2])
        except ValueError:
            continue
        if v >= a.thr:
            tm[f[0], f[1]] = max(tm.get((f[0], f[1]), 0.0), v)

    byq = defaultdict(list)
    for (c1, c2), v in tm.items():
        byq[c1].append(c2)
    db_pos = {int(j): k for k, j in enumerate(db)}
    leak = np.zeros((len(q), len(db)), dtype=bool)
    for qi, i in enumerate(q):
        qc = [f"{meta[i]['case']}_{c}" for c in (meta[i].get('chains') or [])]
        hit = set()
        for c in qc:
            for c2 in byq.get(c, ()):
                for j in chain2p.get(c2, ()):
                    if ccd[j] == ccd[i]:
                        hit.add(db_pos[j])
        if hit:
            leak[qi, list(hit)] = True
        if qi % 400 == 0:
            print(f'  mask {qi}/{len(q)}', flush=True)

    nq_aff = int(leak.any(1).sum())
    # --- 口径掩码（与 eval_v3_cross 同构） ---
    if a.mode == 'split':
        mm = np.ones((len(q), len(db)), dtype=bool)
    else:
        units = json.load(open(a.units))
        U = [set(units.get(f"{m['case']}|{m['site']}", [])) for m in meta]
        cc = json.load(open(f'{a.data}/chain_clusters.json'))['clu3']
        L = [{cc[f"{m['case']}|{ch}"] for ch in (m.get('chains') or []) if cc.get(f"{m['case']}|{ch}")}
             for m in meta]
        Um = sparse_overlap(U)
        Lm = sparse_overlap(L)

        def folds_of(us):
            s_ = set()
            for u in us:
                if u.startswith('cath:'):
                    s_.add('cath:' + '.'.join(u.split(':')[1].split('.')[:3]))
                elif u.startswith('scop:'):
                    s_.add('scop:' + '.'.join(u.split(':')[1].split('.')[:2]))
            return s_
        F = [folds_of(u) for u in U]
        Fm = sparse_overlap(F)
        ov_u = (Um[q] @ Um[db].T).toarray() > 0
        ov_l = (Lm[q] @ Lm[db].T).toarray() > 0
        has_fold = np.array([len(f) > 0 for f in F])[q]
        if a.mode == 'crossunit+chainclean':
            mm = ~ov_u & ~ov_l
        else:
            ov_f = (Fm[q] @ Fm[db].T).toarray() > 0
            mm = ~ov_f & has_fold[:, None]
    same_all = (ccd[q][:, None] == ccd[db][None, :])
    keep = mm.any(1) & (same_all & mm).any(1) & (same_all & mm & ~leak).any(1)
    print(f'[{a.mode}] queries={len(q)} → keep={int(keep.sum())}')
    q = q[keep]; mm = mm[keep]; leak = leak[keep]

    print(f'被掩码的 (query,candidate) 对：{int(leak.sum())} / {leak.size}'
          f'（{100*leak.sum()/leak.size:.3f}%）；'
          f'至少被删 1 个候选的 query：{nq_aff}（{100*nq_aff/len(q):.1f}%），'
          f'平均每个 {leak.sum()/max(nq_aff,1):.1f} 个候选')

    V = {'A': A, 'B': B, 'C': C,
         'AB': l2n(np.hstack([A, B])), 'BC': l2n(np.hstack([B, C]))}
    perq = {'case': np.array([meta[i]['case'] for i in q]),
            'site': np.array([meta[i]['site'] for i in q], dtype=np.int64)}
    for name in ('A', 'B', 'C', 'AB', 'BC'):
        need_c = 'C' in name
        S = V[name][q] @ V[name][db].T
        S[~mm] = -np.inf
        S[leak] = -np.inf
        if need_c:
            S[:, ~c_ok[db]] = -np.inf
        rel = (ccd[q][:, None] == ccd[db][None, :]) & mm & ~leak
        r1, r10, ap_, aucq = rank_metrics(S, rel)
        if need_c and (~c_ok[q]).any():
            bad = ~c_ok[q]
            r1[bad] = r10[bad] = ap_[bad] = aucq[bad] = np.nan
        print(f'  {name}: R@1={np.nanmean(r1):.3f} R@10={np.nanmean(r10):.3f} '
              f'mAP={np.nanmean(ap_):.3f} AUC={np.nanmean(aucq):.3f}')
        perq[f'{name}_R1'] = r1; perq[f'{name}_AUC'] = aucq
    if a.out:
        np.savez_compressed(a.out, **perq)
        print('saved', a.out, len(q))


if __name__ == '__main__':
    main()
