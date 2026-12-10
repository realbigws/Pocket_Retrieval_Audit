#!/usr/bin/env python3
"""P2：held-out 双半设计（回应 "v6 是 transductive、控制可能只对被测 query 有效"）。

设计
----
把 862 个 test case 按 case 随机分成两半 A/B（seed 17）。对每一半 H：
  * v5      : 完整 v5 库（无控制）
  * own     : 库减去 E(H)   —— 只用 H 自己的命中推出的排除集（与 v6 同构，transductive）
  * heldout : 库减去 E(H')  —— 用**另一半**推出的排除集（控制从未看过 H 的 query）
若 held-out 控制也能让 C 塌、B 稳，则说明泄漏结构是冗余的，v6 的结论不依赖"把被测 query
自己的答案删掉"。

E(H) = {case(t) : ∃ query q∈H, target t∈v5 库, ccd 相同且 TM(chain(q),chain(t)) ≥ 0.7}。

输出：bench/dual_half_20261207.json + .md，含 R@1/AUC、Δ 与 case-cluster bootstrap CI、
被 E(H') 覆盖的 H 泄漏目标比例、E(A)/E(B) 的 Jaccard。
"""
import argparse
import json
import sys
from collections import defaultdict

import numpy as np

HERE = sys.path[0] if sys.path[0].endswith('bench') else None
sys.path.insert(0, '/ssdcache/kimi-local/dev/ps2_runs/ps2_surpass_20261104/pocket_search')
sys.path.insert(0, '/ssdcache/kimi-local/dev/ps2_runs/ps2_surpass_20261104/pocket_search/domain_split')
import descriptor_eval as DE          # noqa: E402
from eval_v3_cross import l2n          # noqa: E402  (eval_v2 re-exports)

ROOT = '/ssdcache/kimi-local/dev/ps2_runs/ps2_surpass_20261104/pocket_search'
THR = 0.7
SEED = 17
NB = 2000


def rank_metrics(S, rel):
    r1 = np.full(len(S), np.nan); auc = np.full(len(S), np.nan)
    for i in range(len(S)):
        if not rel[i].any():
            continue
        order = np.argsort(-S[i])
        r = rel[i][order]
        r1[i] = 1.0 if r[0] else 0.0
        npos = int(r.sum()); nneg = len(r) - npos
        if npos and nneg:
            desc = np.where(r)[0] + 1
            asc = len(r) - desc + 1
            auc[i] = (asc.sum() - npos * (npos + 1) / 2) / (npos * nneg)
    return r1, auc


def boot(d, cases, nb=NB, seed=0):
    ok = np.isfinite(d)
    d = d[ok]; cs = cases[ok]
    u = np.unique(cs)
    idx = {c: np.where(cs == c)[0] for c in u}
    sums = np.array([np.nansum(d[idx[c]]) for c in u]); cnt = np.array([len(idx[c]) for c in u], float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(u), size=(nb, len(u)))
    num = sums[pick].sum(1); den = cnt[pick].sum(1)
    bs = num / np.maximum(den, 1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=f'{ROOT}/data10k_geo2')
    ap.add_argument('--b', default=f'{ROOT}/runs_b_geo2')
    ap.add_argument('--c', default=f'{ROOT}/runs_c_v2')
    ap.add_argument('--split', default=f'{ROOT}/domain_split/split_v5.json')
    ap.add_argument('--tm', default=f'{ROOT}/tmp_chains_tm.m8')
    ap.add_argument('--gpu', default='1')
    ap.add_argument('--out', default=f'{ROOT}/bench/dual_half_20261207')
    a = ap.parse_args()
    import os
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', a.gpu)

    meta = json.load(open(f'{a.data}/pockets_meta.json'))['meta']
    split = json.load(open(a.split))
    n = len(meta)
    ccd = np.array([m['ccd'] or 'NA' for m in meta])
    case = np.array([m['case'] for m in meta])
    grp = np.array([split[m['case']] for m in meta])

    # representations
    coords_l, feats_l, rid_l = DE.load_lists(a.data)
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
    C = np.zeros((n, d['emb'].shape[1]), np.float32); C[d['idx']] = d['emb']
    c_ok = np.linalg.norm(C, axis=1) > 1e-8
    try:
        tr = json.load(open(f'{ROOT}/domain_split/pockets_c_trunc.json'))
        frac = np.ones(n, np.float32)
        for k, v in tr.items():
            frac[int(k)] = v['frac']
        c_ok &= frac >= 0.8
    except FileNotFoundError:
        pass
    C = l2n(C)
    V = {'A': A, 'B': B, 'C': C, 'AB': l2n(np.hstack([A, B])), 'BC': l2n(np.hstack([B, C]))}

    db = np.where(grp != 'test')[0]
    from collections import Counter
    cnt = Counter(ccd[db])
    q = np.array([i for i in np.where(grp == 'test')[0] if cnt.get(ccd[i], 0) >= 2])
    print(f'db={len(db)} queries={len(q)} cases={len(set(case[q]))}')

    # halves (case level)
    cases = np.array(sorted(set(case[q])))
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(cases))
    half = np.zeros(len(cases), int); half[perm[:len(cases) // 2]] = 1
    case_half = dict(zip(cases, half))

    # TM -> chain hits
    chain2p = defaultdict(list)
    for j in db:
        for c in (meta[j].get('chains') or []):
            chain2p[f"{meta[j]['case']}_{c}"].append(j)
    tm = defaultdict(list)
    for ln in open(a.tm):
        f = ln.rstrip('\n').split('\t')
        if len(f) < 3:
            continue
        try:
            v = float(f[2])
        except ValueError:
            continue
        if v >= THR:
            tm[f[0]].append(f[1])

    # leak targets per query (case level)
    tgt_case = []
    for i in q:
        s = set()
        for c in (meta[i].get('chains') or []):
            for c2 in tm.get(f"{meta[i]['case']}_{c}", ()):
                for j in chain2p.get(c2, ()):
                    if ccd[j] == ccd[i]:
                        s.add(case[j])
        tgt_case.append(s)
    tgt_case = np.array(tgt_case, dtype=object)

    E = {}
    for h in (0, 1):
        m = np.array([case_half[c] == h for c in case[q]])
        E[h] = set().union(*[tgt_case[i] for i in np.where(m)[0]]) if m.any() else set()
    jac = len(E[0] & E[1]) / max(len(E[0] | E[1]), 1)
    print(f'E(half0)={len(E[0])} E(half1)={len(E[1])} jaccard={jac:.3f}')

    # score matrices once (full db), then mask columns per library
    S = {k: (V[k][q] @ V[k][db].T).astype(np.float32) for k in V}
    c_ok_db = c_ok[db]

    libs = {
        'v5': set(),
        'own': E,
        'heldout': {0: E[1], 1: E[0]},
    }
    res = {}
    for h in (0, 1):
        mq = np.array([case_half[c] == h for c in case[q]])
        res[h] = {'n_query': int(mq.sum()), 'n_case': int(len(set(case[q][mq])))}
        for lname in libs:
            excl = libs['own'][h] if lname == 'own' else (libs['heldout'][h] if lname == 'heldout' else set())
            keep_db = np.array([case[j] not in excl for j in db])
            rel = (ccd[q][:, None] == ccd[db][None, :])[:, keep_db]
            out = {}
            for k in V:
                Sk = S[k][mq][:, keep_db]
                if k in ('C', 'BC'):
                    r1, au = rank_metrics(Sk, rel[mq] & c_ok_db[keep_db][None, :])
                    vq = c_ok[q][mq]
                    r1 = np.where(vq, r1, np.nan); au = np.where(vq, au, np.nan)
                else:
                    r1, au = rank_metrics(Sk, rel[mq])
                out[k] = (float(np.nanmean(r1)), float(np.nanmean(au)),
                          int(np.isfinite(r1).sum()))
            res[h][lname] = out
            print(f'half{h} {lname:8} ' + ' '.join(f'{k}:{out[k][0]:.3f}/{out[k][1]:.3f}' for k in V))

    # deltas vs v5 with case-level cluster bootstrap
    deltas = {}
    for h in (0, 1):
        mq = np.array([case_half[c] == h for c in case[q]])
        for lname in ('own', 'heldout'):
            excl = E[h] if lname == 'own' else E[1 - h]
            keep_db = np.array([case[j] not in excl for j in db])
            rel = (ccd[q][:, None] == ccd[db][None, :])[:, keep_db]
            for k in V:
                base = {}
                for tag, kd in (('v5', np.ones(len(db), bool)), (lname, keep_db)):
                    rl = (ccd[q][:, None] == ccd[db][None, :])[:, kd]
                    Sk = S[k][mq][:, kd]
                    if k in ('C', 'BC'):
                        r1, au = rank_metrics(Sk, rl[mq] & c_ok_db[kd][None, :])
                        vq = c_ok[q][mq]
                        r1 = np.where(vq, r1, np.nan); au = np.where(vq, au, np.nan)
                    else:
                        r1, au = rank_metrics(Sk, rl[mq])
                    base[tag] = (r1, au)
                cs = case[q][mq]
                d1 = boot(base[lname][0] - base['v5'][0], cs)
                d2 = boot(base[lname][1] - base['v5'][1], cs)
                deltas[(h, lname, k)] = {'R1': d1, 'AUC': d2}

    # coverage: H 的泄漏目标有多少被 E(H') 覆盖
    cov = {}
    for h in (0, 1):
        m = np.array([case_half[c] == h for c in case[q]])
        tot = ncov = 0
        for i in np.where(m)[0]:
            for c in tgt_case[i]:
                tot += 1
                if c in E[1 - h]:
                    ncov += 1
        cov[h] = (ncov, tot, ncov / max(tot, 1))

    outj = {'jaccard': jac, 'E_size': {str(k): len(v) for k, v in E.items()},
            'coverage': {str(k): v for k, v in cov.items()},
            'res': {str(h): res[h] for h in res},
            'deltas': {f'{h}|{l}|{k}': v for (h, l, k), v in deltas.items()},
            'n_queries': int(len(q)), 'n_db': int(len(db))}
    json.dump(outj, open(f'{a.out}.json', 'w'), indent=1, default=str)

    with open(f'{a.out}.md', 'w') as f:
        f.write('# P2：held-out 双半设计（2026-12-07）\n\n')
        f.write(f'test case 分半（seed {SEED}）；可计 query {len(q)}，库 {len(db)}。'
                f'E(half0)={len(E[0])} case，E(half1)={len(E[1])}，Jaccard={jac:.3f}。\n\n')
        f.write('## 覆盖率：H 的泄漏目标被 E(H′)（held-out 控制）覆盖的比例\n\n')
        f.write('| half | 覆盖 / 总数 | 比例 |\n|---|---:|---:|\n')
        for h in (0, 1):
            f.write(f'| {h} | {cov[h][0]} / {cov[h][1]} | {cov[h][2]:.1%} |\n')
        f.write('\n## R@1 / AUC（每半，三种库）\n\n')
        for h in (0, 1):
            f.write(f'### half {h}（{res[h]["n_query"]} queries / {res[h]["n_case"]} cases）\n\n')
            f.write('| lib | ' + ' | '.join(V) + ' |\n|---|---:|---:|---:|---:|---:|\n')
            for l in ('v5', 'own', 'heldout'):
                cells = ' | '.join(f'{res[h][l][k][0]:.3f} / {res[h][l][k][1]:.3f}' for k in V)
                f.write(f'| {l} | {cells} |\n')
            f.write('\n')
        f.write('## Δ vs v5（case 级 cluster bootstrap，95% CI）\n\n')
        f.write('| half | lib | method | ΔR@1 | ΔAUC |\n|---|---|---|---|---|\n')
        for (h, l, k), v in deltas.items():
            f.write(f'| {h} | {l} | {k} | {v["R1"][0]:+.3f} [{v["R1"][1]:+.3f},{v["R1"][2]:+.3f}] | '
                    f'{v["AUC"][0]:+.3f} [{v["AUC"][1]:+.3f},{v["AUC"][2]:+.3f}] |\n')
    print('wrote', a.out)


if __name__ == '__main__':
    main()
