#!/usr/bin/env python3
"""v3 评测（向量化）：三种口径一次算完。

1. `split`      db = 非 test 口袋（split_v3.json）
2. `crossunit`  逐 query 剔除与之共享任一域单元（Pfam/CATH/SCOP）的候选
3. `crossunit+chainclean`  再剔除与之共享 mmseqs 0.3 链簇的候选
   → 剩下的正对 = 同配体、不同家族、且无 ≥30% 同源链。这是"结构能否超越同源"的干净检验。

用法: eval_v3_cross.py [--b ../runs_b_v3] [--c ../runs_c_v2]
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy.sparse import csr_matrix

sys.path.insert(0, '..')
import descriptor_eval as DE                                  # noqa: E402
from eval_v2 import boot_ci, l2n                                # noqa: E402


def sparse_overlap(sets):
    """sets: list[set[str]] → 0/1 sparse matrix (n × vocab)"""
    voc, rows, cols = {}, [], []
    for i, s in enumerate(sets):
        for x in s:
            j = voc.setdefault(x, len(voc))
            rows.append(i); cols.append(j)
    m = np.ones(len(rows), dtype=np.float32)
    return csr_matrix((m, (rows, cols)), shape=(len(sets), len(voc)))


def rank_metrics(S, rel):
    """S: (Q, N) scores, rel: (Q, N) bool → r1, r10, mAP, auc（**逐 query** 算，审计 P0-2 修正）。

    审计指出：原 AUC 把不同 query 的负样本池在一起，query i 的正样本会与 query i' 的负样本比较，
    而余弦分数跨 query 尺度不可比。这里改为 query 内 AUC：
        AUC_q = (Σ rank⁺ - n⁺(n⁺+1)/2) / (n⁺·n⁻)
    再对 query 取平均（macro-AUC）；n⁺ 或 n⁻ 为 0 的 query 记 NaN。
    """
    r1 = np.zeros(len(S)); r10 = np.zeros(len(S)); aps = np.zeros(len(S)); aucs = np.zeros(len(S))
    for i in range(len(S)):
        order = np.argsort(-S[i])
        r = rel[i][order]
        if not r.any():
            r1[i] = r10[i] = aps[i] = aucs[i] = np.nan
            continue
        r1[i] = 1.0 if r[0] else 0.0
        r10[i] = 1.0 if r[:10].any() else 0.0
        hits, prec = 0, []
        for j, x in enumerate(r):
            if x:
                hits += 1; prec.append(hits / (j + 1))
        aps[i] = float(np.mean(prec))
        npos = int(r.sum()); nneg = len(r) - npos
        if npos and nneg:
            desc = np.where(r)[0] + 1               # 1-based **降序** rank
            asc = len(r) - desc + 1                 # 转成升序 rank 再套 Mann-Whitney
            aucs[i] = float((asc.sum() - npos * (npos + 1) / 2) / (npos * nneg))
        else:
            aucs[i] = np.nan
    return r1, r10, aps, aucs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='../data10k_v2')
    ap.add_argument('--b', default='../runs_b_v3')
    ap.add_argument('--c', default='../runs_c_v2')
    ap.add_argument('--split', default='split_v3.json')
    ap.add_argument('--units', default='pocket_domain_units.json')
    ap.add_argument('--chiral', default='../chiral_feats.npz',
                    help='A 手性特征（+300 维）；缺失则跳过 A2 方法')
    ap.add_argument('--c-trunc', type=float, default=0.8,
                    help='C(ESM) 方法的截断阈值：frac(res65 进入 1022 内) < 阈值 的口袋从 C 的查询/库中剔除；0=不剔除')
    ap.add_argument('--boot', type=int, default=3000)
    a = ap.parse_args()

    coords_l, feats_l, res_l = DE.load_lists(a.data)
    meta = json.load(open(f'{a.data}/pockets_meta.json'))['meta']
    split = json.load(open(a.split))
    units = json.load(open(a.units))
    cc = json.load(open(f'{a.data}/chain_clusters.json'))['clu3']
    n = len(meta)
    ccd = np.array([m['ccd'] or 'NA' for m in meta])
    case = np.array([m['case'] for m in meta])
    grp = np.array([split[m['case']] for m in meta])
    U = [set(units.get(f"{m['case']}|{m['site']}", [])) for m in meta]
    L = [{cc[f"{m['case']}|{ch}"] for ch in m['chains'] if cc.get(f"{m['case']}|{ch}")} for m in meta]

    V = {}
    A = l2n(np.vstack([DE.descriptor(coords_l[i], feats_l[i], res_l[i]) for i in range(n)]))
    V['A'] = A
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
    if (~valid_c).any():
        print(f'[C] 零向量口袋 {int((~valid_c).sum())} 个（从 C 的候选库中剔除）')
    frac = np.ones(n, dtype=np.float32)
    try:
        tr = json.load(open('pockets_c_trunc.json'))
        for k, v in tr.items():
            frac[int(k)] = v['frac']
        print(f'[C] 截断标注：{sum(1 for v in tr.values() if v["chains_trunc"])} 个口袋涉及 >1022 aa 链，'
              f'{sum(1 for v in tr.values() if v["frac"] < a.c_trunc)} 个 frac<{a.c_trunc}')
    except FileNotFoundError:
        print('[C] 未找到 pockets_c_trunc.json，按 frac=1 处理')
    c_ok = valid_c & (frac >= a.c_trunc if a.c_trunc > 0 else np.ones(n, dtype=bool))
    V['C'] = l2n(C)
    V['AB'] = l2n(np.hstack([V['A'], V['B']]))
    V['AC'] = l2n(np.hstack([V['A'], V['C']]))
    V['BC'] = l2n(np.hstack([V['B'], V['C']]))
    METHODS = ['A', 'B', 'C', 'AB', 'AC', 'BC']
    try:
        ch = np.load(a.chiral)['chiral']
        if ch.shape[0] == n:
            CH = l2n(ch)
            V['A2'] = l2n(np.hstack([V['A'], CH]))
            V['A2B'] = l2n(np.hstack([V['A'], CH, V['B']]))
            METHODS += ['A2', 'A2B']
            print(f'[A2] 手性特征已加载：{ch.shape}')
        else:
            print(f'[A2] 行数不符（{ch.shape[0]} vs {n}），跳过')
    except FileNotFoundError:
        print('[A2] 未找到手性特征，跳过')

    db = np.where(grp != 'test')[0]
    cnt = Counter(ccd[db])
    q_all = np.array([i for i in np.where(grp == 'test')[0] if cnt.get(ccd[i], 0) >= 2])
    print(f'pockets={n} db={len(db)} test_queries={len(q_all)}')
    for k in ('train', 'val', 'test'):
        m_ = grp == k
        hasu = np.array([len(u) > 0 for u in U])[m_]
        print(f'  {k:5s} n={m_.sum():5d}  with_unit={100*hasu.mean():5.1f}%')

    Um = sparse_overlap(U)
    Lm = sparse_overlap(L)

    def folds_of(units):
        s = set()
        for u in units:
            if u.startswith('cath:'):
                s.add('cath:' + '.'.join(u.split(':')[1].split('.')[:3]))   # c.t.a = topology
            elif u.startswith('scop:'):
                s.add('scop:' + '.'.join(u.split(':')[1].split('.')[:2]))   # x.y = fold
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
        'crossunit': base & ~ov_u,
        'crossunit+chainclean': base & ~ov_u & ~ov_l,
        'crossfold': base & ~ov_f & has_fold[q_all][:, None],
        'crossfold+chainclean': base & ~ov_f & ~ov_l & has_fold[q_all][:, None],
    }
    rel_base = (ccd[q_all][:, None] == ccd[db][None, :])

    for mname, mask in modes.items():
        keep_q = mask.any(axis=1) & (rel_base & mask).any(axis=1)
        q = q_all[keep_q]
        mm = mask[keep_q]
        rel = rel_base[keep_q] & mm        # 审计 P0-3：被 mask 掉的正例不能算进 npos/nneg
        npos = (rel & mm).sum(axis=1)
        print(f'\n[{mname}] queries={int(keep_q.sum())} (有同 CCD 正对)；'
              f'test 口袋 {int((grp=="test").sum())}，不可计 {int((grp=="test").sum()-keep_q.sum())}；'
              f'正对数中位 {int(np.median(npos))}')
        print(f'{"method".ljust(6)}{"R@1":>8}{"R@10":>8}{"mAP":>8}{"AUCq":>8}')
        res = {}
        for k in METHODS:
            S = V[k][q] @ V[k][db].T
            S = np.where(mm, S, -np.inf)
            if 'C' in k:                      # 审计 P0-4：零向量 + 截断过度的口袋从 C 的库里剔除
                S[:, ~c_ok[db]] = -np.inf
            r1, r10, aps, aucq = rank_metrics(S, rel)
            if 'C' in k and (~c_ok[q]).any():     # 截断过度的 query 不参与 C 的指标
                bad = ~c_ok[q]
                r1[bad] = r10[bad] = aps[bad] = aucq[bad] = np.nan
            res[k] = (r1, r10, aps, aucq)
            print(f'{k.ljust(6)}{np.nanmean(r1):8.3f}{np.nanmean(r10):8.3f}'
                  f'{np.nanmean(aps):8.3f}{np.nanmean(aucq):8.3f}')
        if mname == 'crossunit+chainclean':
            # 审计 P0-1/2：按配体类报告 + 宏平均（避免单一类左右 aggregate）
            cq = ccd[q]
            from collections import Counter as _C
            cnt = _C(cq.tolist())
            top = [c for c, _n in cnt.most_common(8)]
            print('\n  按配体类（n≥20）:')
            print('  ' + 'ccd'.ljust(6) + 'n'.rjust(6) + ''.join(k.rjust(7) for k in METHODS))
            for c in top:
                sel = cq == c
                if sel.sum() < 20:
                    continue
                print('  ' + str(c).ljust(6) + str(int(sel.sum())).rjust(6) +
                      ''.join(f'{np.nanmean(res[k][0][sel]):7.3f}' for k in METHODS))
            big = [c for c, nn in cnt.items() if nn >= 20]
            if big:
                print('  宏平均（' + str(len(big)) + ' 类 n≥20）: ' +
                      ' '.join(f'{k}={np.mean([np.nanmean(res[k][0][cq == c]) for c in big]):.3f}'
                               for k in ('A', 'B', 'C', 'AB', 'BC')))
            nong = cq != 'GSH'
            if nong.sum() and (cq == 'GSH').sum() > 10:
                print('  剔除 GSH（n=' + str(int(nong.sum())) + '）: ' +
                      ' '.join(f'{k}={np.nanmean(res[k][0][nong]):.3f}' for k in ('A', 'B', 'C', 'AB', 'BC')))
            cases_q = list(case[q])
            print()
            for name, (k1, k2) in {'C-B': ('C', 'B'), 'AB-B': ('AB', 'B'),
                                   'AB-A': ('AB', 'A'), 'BC-B': ('BC', 'B'),
                                   'BC-C': ('BC', 'C'), 'C-A': ('C', 'A')}.items():
                dlt = np.nan_to_num(res[k1][0]) - np.nan_to_num(res[k2][0])
                lo, hi = boot_ci(cases_q, list(dlt), n=a.boot)
                print(f'ΔR@1 {name} = {dlt.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]')


if __name__ == '__main__':
    main()
