#!/usr/bin/env python3
"""标签粒度重评：把"同 CCD"二元相关性换成 Morgan Tanimoto 分级相关性。

动机（2026-12-06）：
  现有全部检索结论都用 rel = (ccd_q == ccd_t)。但库里每个 query 的同 CCD 正例中位仅 11 个，
  而"化学相似但不同 CCD（T>=0.5）"的正例中位 66 个、p90 1408 个 → 大量化学上确实相似的命中
  被当作负例。结构方法（C）恰好以"找形状像、配体不必同"为特征（D3：C 的 Δlig 仅 .024）。

做法（不改 eval_v3_cross.py，独立脚本）：
  T(i,j) = Tanimoto(ECFP4-1024, CCD_i, CCD_j)，同 CCD 记 1.0；查询 CCD 缺 SMILES 则整条 query 退出。
  1) 二元口径（用于与旧表对照）：exact / T>=.9 / T>=.7 / T>=.5 → R@1, R@10, mAP, AUCq
  2) 分级口径：gain=T 的 nDCG@10/@50；top-1 平均 Tanimoto；T@10 平均
  3) 分 CCD 宏平均（避免 GSH 一类左右 aggregate）

用法：
  OMP_NUM_THREADS=8 python eval_graded.py --data ../data10k_geo2 --b ../runs_b_geo2 \
      --c ../runs_c_v2 --split split_v5.json --c-trunc 0.8 --gpu 0
"""
import argparse
import json
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, '..')
sys.path.insert(0, '.')
import descriptor_eval as DE                                  # noqa: E402
from eval_v2 import boot_ci, l2n                                # noqa: E402
from eval_v3_cross import sparse_overlap, rank_metrics           # noqa: E402

from rdkit import Chem, RDLogger, DataStructs                   # noqa: E402
from rdkit.Chem import AllChem                                  # noqa: E402
RDLogger.DisableLog('rdApp.*')


def tanimoto_by_ccd(q_ccd, db_ccd, smiles):
    """返回 (len(q_ccd), len(db_ccd)) 的 Tanimoto 矩阵；缺 SMILES 的行/列留 0。"""
    cache = {}

    def fp(c):
        if c in cache:
            return cache[c]
        s = smiles.get(c)
        m = Chem.MolFromSmiles(s) if s else None
        v = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024) if m is not None else None
        cache[c] = v
        return v

    qf = [fp(c) for c in q_ccd]
    tf = [fp(c) for c in db_ccd]
    M = np.zeros((len(q_ccd), len(db_ccd)), np.float32)
    tgt = [(j, v) for j, v in enumerate(tf) if v is not None]
    for i, f in enumerate(qf):
        if f is None:
            continue
        sims = DataStructs.BulkTanimotoSimilarity(f, [v for _, v in tgt])
        for (j, _), s in zip(tgt, sims):
            M[i, j] = s
    return M


def expand_ccd_matrix(M, q_idx, db_idx, q_ccd_idx, db_ccd_idx):
    """把 (unique_q_ccd, unique_db_ccd) 展开成 (len(q_idx), len(db_idx))。"""
    return M[q_ccd_idx[q_idx]][:, db_ccd_idx[db_idx]]


def graded_metrics(S, T, ks=(1, 10, 50)):
    """S/T 同形状；mask 掉的候选 S=-inf。返回 top-k 平均增益 / nDCG@k。"""
    out = {}
    for k in ks:
        gains, ndcgs = [], []
        for i in range(len(S)):
            order = np.argsort(-S[i])[:k]
            g = T[i][order]
            disc = 1.0 / np.log2(np.arange(2, len(g) + 2))
            dcg = float((g * disc).sum())
            ideal = np.sort(T[i])[::-1][:k]
            idcg = float((ideal * 1.0 / np.log2(np.arange(2, len(ideal) + 2))).sum())
            gains.append(float(g[0]) if k == 1 else float(g.mean()))
            ndcgs.append(dcg / idcg if idcg > 0 else np.nan)
        out[f'g@{k}'] = np.array(gains)
        out[f'ndcg@{k}'] = np.array(ndcgs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='../data10k_geo2')
    ap.add_argument('--b', default='../runs_b_geo2')
    ap.add_argument('--c', default='../runs_c_v2')
    ap.add_argument('--split', default='split_v5.json')
    ap.add_argument('--units', default='pocket_domain_units.json')
    ap.add_argument('--smiles', default='../ps2_link/ccd_smiles.json')
    ap.add_argument('--c-trunc', type=float, default=0.8)
    ap.add_argument('--boot', type=int, default=3000)
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--modes', default='split,crossfold')
    ap.add_argument('--query-list', default='', help='fixed query set (case|site per line)')
    ap.add_argument('--tag', default='', help='output filename suffix')
    a = ap.parse_args()

    import os
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', a.gpu)

    coords_l, feats_l, res_l = DE.load_lists(a.data)
    meta = json.load(open(f'{a.data}/pockets_meta.json'))['meta']
    split = json.load(open(a.split))
    units = json.load(open(a.units))
    cc = json.load(open(f'{a.data}/chain_clusters.json'))['clu3']
    smiles = json.load(open(a.smiles))
    n = len(meta)
    ccd = np.array([m['ccd'] or 'NA' for m in meta])
    case = np.array([m['case'] for m in meta])
    grp = np.array([split[m['case']] for m in meta])
    U = [set(units.get(f"{m['case']}|{m['site']}", [])) for m in meta]
    L = [{cc[f"{m['case']}|{ch}"] for ch in m['chains'] if cc.get(f"{m['case']}|{ch}")} for m in meta]

    V = {}
    V['A'] = l2n(np.vstack([DE.descriptor(coords_l[i], feats_l[i], res_l[i]) for i in range(n)]))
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
    V['B'] = l2n(np.vstack(embs))
    d = np.load(f'{a.c}/esm_emb.npz')
    C = np.zeros((n, d['emb'].shape[1]), dtype=np.float32)
    C[d['idx']] = d['emb']
    valid_c = np.linalg.norm(C, axis=1) > 1e-8
    frac = np.ones(n, dtype=np.float32)
    try:
        tr = json.load(open('pockets_c_trunc.json'))
        for k, v in tr.items():
            frac[int(k)] = v['frac']
    except FileNotFoundError:
        pass
    c_ok = valid_c & (frac >= a.c_trunc if a.c_trunc > 0 else np.ones(n, dtype=bool))
    V['C'] = l2n(C)
    V['AB'] = l2n(np.hstack([V['A'], V['B']]))
    V['BC'] = l2n(np.hstack([V['B'], V['C']]))
    METHODS = ['A', 'B', 'C', 'AB', 'BC']

    db = np.where(np.isin(grp, ('train', 'val')))[0]   # v6: 'excluded' 不进库
    cnt = Counter(ccd[db])
    q_all = np.array([i for i in np.where(grp == 'test')[0] if cnt.get(ccd[i], 0) >= 2])
    if a.query_list and os.path.exists(a.query_list):
        want = {tuple(x.strip().split('|')) for x in open(a.query_list) if x.strip()}
        keep = np.array([i for i in q_all if (meta[i]['case'], str(meta[i]['site'])) in want])
        print(f'[query-list] fixed queries: {len(keep)} (countable {len(q_all)}; list {len(want)})')
        q_all = keep
    print(f'pockets={n} db={len(db)} test_queries={len(q_all)}')

    Um = sparse_overlap(U)
    Lm = sparse_overlap(L)

    def folds_of(units_):
        s = set()
        for u in units_:
            if u.startswith('cath:'):
                s.add('cath:' + '.'.join(u.split(':')[1].split('.')[:3]))
            elif u.startswith('scop:'):
                s.add('scop:' + '.'.join(u.split(':')[1].split('.')[:2]))
        return s

    F = [folds_of(u) for u in U]
    Fm = sparse_overlap(F)
    ov_u = (Um[q_all] @ Um[db].T).toarray() > 0
    ov_l = (Lm[q_all] @ Lm[db].T).toarray() > 0
    ov_f = (Fm[q_all] @ Fm[db].T).toarray() > 0 if Fm.shape[1] else np.zeros_like(ov_u)
    has_fold = np.array([len(f) > 0 for f in F])
    base = np.ones((len(q_all), len(db)), dtype=bool)
    modes = {
        'split': base,
        'crossunit+chainclean': base & ~ov_u & ~ov_l,
        'crossfold': base & ~ov_f & has_fold[q_all][:, None],
    }
    # --- CCD 级 Tanimoto 矩阵（只在用到的 CCD 上算） ---
    q_ccd = sorted({ccd[i] for i in q_all})
    db_ccd = sorted({ccd[i] for i in db})
    Mcc = tanimoto_by_ccd(q_ccd, db_ccd, smiles)
    q_has = np.array([smiles.get(c) is not None and
                      Chem.MolFromSmiles(smiles.get(c) or '') is not None for c in q_ccd])
    print(f'CCD 级：query 类型 {len(q_ccd)}（有 SMILES {int(q_has.sum())}），db 类型 {len(db_ccd)}')
    q_pos = {c: i for i, c in enumerate(q_ccd)}
    d_pos = {c: i for i, c in enumerate(db_ccd)}
    qi = np.array([q_pos[c] for c in ccd[q_all]])
    di = np.array([d_pos[c] for c in ccd[db]])
    T_all = Mcc[qi][:, di].copy()
    same = (ccd[q_all][:, None] == ccd[db][None, :])
    T_all = np.where(same, 1.0, T_all)

    sel_modes = [m for m in a.modes.split(',') if m in modes]
    result = {}
    for mname in sel_modes:
        mask = modes[mname]
        keep_q = mask.any(axis=1) & (same & mask).any(axis=1)
        q = q_all[keep_q]
        mm = mask[keep_q]
        rel_exact = same[keep_q] & mm
        T = np.where(mm, T_all[keep_q], 0.0)
        okq = q_has[qi[keep_q]]
        print(f'\n=== [{mname}] queries={int(keep_q.sum())}（有 SMILES {int(okq.sum())}）'
              f' 正例中位 {int(np.median(rel_exact.sum(1)))}')
        rows = {}
        for k in METHODS:
            S = V[k][q] @ V[k][db].T
            S = np.where(mm, S, -np.inf)
            if 'C' in k:
                S[:, ~c_ok[db]] = -np.inf
            ok = okq.copy()
            if 'C' in k:
                ok &= c_ok[q]
            # 1) 二元口径
            r = {}
            for tag, rel in (('exact', rel_exact),):
                r1, r10, aps, aucq = rank_metrics(S, rel)
                r[tag] = (np.where(ok, r1, np.nan), np.where(ok, r10, np.nan),
                          np.where(ok, aps, np.nan), np.where(ok, aucq, np.nan))
            for th in (0.9, 0.7, 0.5):
                rel = (T >= th) & mm
                r1, r10, aps, aucq = rank_metrics(S, rel)
                r[f'T>={th}'] = (np.where(ok, r1, np.nan), np.where(ok, r10, np.nan),
                                 np.where(ok, aps, np.nan), np.where(ok, aucq, np.nan))
            # 2) 分级口径
            g = graded_metrics(S, T, ks=(1, 10, 50))
            rows[k] = (r, g, ok)

        def show(title, fn, fmt='{:>9.3f}'):
            print(f'\n[{title}]')
            print('method'.ljust(7) + ''.join(f'{h:>9}' for h in fn['cols']))
            for k in METHODS:
                print(k.ljust(7) + ''.join(fmt.format(v) for v in fn['f'](rows[k])))

        # 二元 exact（与旧表对照）
        show('二元 exact（同 CCD，应与旧表一致）',
             {'cols': ['R@1', 'R@10', 'mAP', 'AUCq'],
              'f': lambda rw: [np.nanmean(x) for x in rw[0]['exact']]})
        for th in (0.9, 0.7, 0.5):
            show(f'二元 T>={th}',
                 {'cols': ['R@1', 'R@10', 'mAP', 'AUCq'],
                  'f': lambda rw, th=th: [np.nanmean(x) for x in rw[0][f'T>={th}']]})
        show('分级：top-1 Tanimoto / mean T@10 / nDCG@10 / nDCG@50',
             {'cols': ['T@1', 'T@10', 'nDCG@10', 'nDCG@50'],
              'f': lambda rw: [np.nanmean(rw[1]['g@1']), np.nanmean(rw[1]['g@10']),
                               np.nanmean(rw[1]['ndcg@10']), np.nanmean(rw[1]['ndcg@50'])]})

        # 3) 分 CCD 宏平均（n>=20）
        cq = ccd[q]
        ccount = Counter(cq.tolist())
        big = [c for c, nn in ccount.items() if nn >= 20]
        if big:
            print(f'\n[宏平均 {len(big)} 类 n>=20]')
            for k in METHODS:
                sel = np.isin(cq, big)
                v = [np.nanmean(rows[k][1]['g@1'][sel]), np.nanmean(rows[k][1]['ndcg@10'][sel]),
                     np.nanmean(rows[k][0]['exact'][0][sel])]
                print(f'  {k:4s} T@1={v[0]:.3f} nDCG@10={v[1]:.3f} R@1(exact)={v[2]:.3f}')

        # 4) 配对 bootstrap：C-B 的 T@1 / nDCG@10
        cases_q = list(case[q])
        print()
        for name, (k1, k2) in {'C-B': ('C', 'B'), 'BC-B': ('BC', 'B')}.items():
            for mkey, lab in (('g@1', 'T@1'), ('ndcg@10', 'nDCG@10')):
                d = np.nan_to_num(rows[k1][1][mkey]) - np.nan_to_num(rows[k2][1][mkey])
                lo, hi = boot_ci(cases_q, list(d), n=a.boot)
                print(f'Δ{lab} {name} = {d.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]')
        result[mname] = {k: {kk: [float(np.nanmean(x)) for x in vv] for kk, vv in rows[k][0].items()}
                         for k in METHODS}
        np.savez(f'{a.split[:-5]}_graded_{mname.replace("+", "")}{("_" + a.tag) if a.tag else ""}_perq.npz',
                 case=np.array(case[q]), site=np.array([meta[i]['site'] for i in q]),
                 ccd=ccd[q], ok=okq,
                 **{f'{k}_{m}': rows[k][1][m] for k in METHODS
                    for m in ('g@1', 'g@10', 'ndcg@10', 'ndcg@50')},
                 **{f'{k}_exactR1': rows[k][0]['exact'][0] for k in METHODS},
                 **{f'{k}_exactAUC': rows[k][0]['exact'][3] for k in METHODS})

    out = a.split.replace('.json', '') + '_graded_' + '_'.join(sel_modes).replace('+', '') + (('_' + a.tag) if a.tag else '') + '.json'
    with open(out, 'w') as f:
        json.dump({'split': a.split, 'b': a.b, 'c': a.c, 'result': result}, f, indent=1)
    print('\nwrote', out)


if __name__ == '__main__':
    main()
