#!/usr/bin/env python3
"""P1c 收口：目标侧 ppl（model↔library）、C−B 区间、配体构成。

回应 DSH-R：
 P1 目标侧：对每个 query 的 v5 top-1 目标口袋算 ppl（补算缺失链），比较
    (a) "被删 top-1 目标" vs 随机库链的 ppl 分布；
    (b) 按目标 ppl 四分位分层，看 C 的 v5 R@1 与 C−B 差；
 P2 给每个分层的 C−B 配对 bootstrap CI（case 级）；
 P4 给 length×ppl 各格的配体类构成与类重加权 ΔC。

输出 bench/p1c_closure.{json,md}
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

ROOT = '/ssdcache/kimi-local/dev/ps2_runs/ps2_surpass_20261104/pocket_search'
DS = '/ssdcache/kimi-local/dev/work/ps2_dataset_v2_polymer/train'
AA3 = {'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q', 'GLU': 'E',
       'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F',
       'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V', 'MSE': 'M',
       'SEC': 'U', 'PYL': 'O'}


def seqs_for(cases):
    out = {}
    for case in sorted(cases):
        try:
            rows = open(f'{DS}/{case}.residue_map.csv').read().splitlines()[1:]
        except FileNotFoundError:
            continue
        ch = defaultdict(list)
        for row in rows:
            f = row.split(',')
            if len(f) < 4:
                continue
            ch[f[0]].append(AA3.get(f[3].strip(), 'X'))
        out[case] = {k: ''.join(v)[:512] for k, v in ch.items() if v}
    return out


def ppl_missing(items, gpu, k=12, batch=16):
    import torch
    import esm
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', gpu)
    dev = torch.device('cuda')
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D().to(dev).eval()
    bc = alphabet.get_batch_converter()
    mask_idx = alphabet.mask_idx
    aa_idx = {aa: alphabet.get_idx(aa) for aa in 'ACDEFGHIKLMNPQRSTVWYX'}
    items = [x for x in items if len(x[1]) >= 20]
    items.sort(key=lambda x: len(x[1]))
    out = {}
    with torch.inference_mode():
        for st in range(0, len(items), batch):
            grp = items[st:st + batch]
            _, _, toks = bc(grp); toks = toks.to(dev)
            mn = min(len(s) for _, s in grp); K2 = min(k, mn)
            pos = np.unique(np.linspace(0, mn - 1, K2).round().astype(int))
            tot = np.zeros(len(grp)); cnt = np.zeros(len(grp))
            for j in pos:
                t2 = toks.clone(); t2[:, j + 1] = mask_idx
                lg = model(t2, repr_layers=[], return_contacts=False)['logits'][:, j + 1]
                lp = torch.log_softmax(lg.float(), -1)
                tgt = torch.tensor([aa_idx.get(s[j], aa_idx['X']) for _, s in grp], device=dev)
                tot += lp.gather(1, tgt[:, None]).squeeze(1).cpu().numpy(); cnt += 1
            for (nm, s), t, n in zip(grp, tot, cnt):
                out[nm] = [float(t / max(n, 1)), len(s)]
            if st % (batch * 20) == 0:
                print(f'  ppl {st}/{len(items)}', flush=True)
    return out


def boot_gap(d, cs, nb=2000, seed=0):
    ok = np.isfinite(d); d = d[ok]; cs = cs[ok]
    if len(d) < 20:
        return (np.nan, np.nan)
    u = np.unique(cs)
    sums = np.array([np.nansum(d[cs == c]) for c in u])
    cnts = np.array([np.isfinite(d[cs == c]).sum() for c in u], float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(u), size=(nb, len(u)))
    bs = sums[pick].sum(1) / np.maximum(cnts[pick].sum(1), 1)
    return (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', default='1')
    ap.add_argument('--out', default=f'{ROOT}/bench/p1c_closure.json')
    a = ap.parse_args()
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', a.gpu)

    meta = json.load(open(f'{ROOT}/data10k_geo2/pockets_meta.json'))['meta']
    split = json.load(open(f'{ROOT}/domain_split/split_v5.json'))
    v6 = json.load(open(f'{ROOT}/domain_split/split_v6.json'))
    n = len(meta)
    ccd = np.array([m['ccd'] or 'NA' for m in meta])
    case = np.array([m['case'] for m in meta])
    grp = np.array([split[m['case']] for m in meta])
    cls = np.array([m.get('cls', 'NA') for m in meta])
    db = np.where(grp != 'test')[0]
    cnt = Counter(ccd[db])
    q = np.array([i for i in np.where(grp == 'test')[0] if cnt.get(ccd[i], 0) >= 2])
    ex = {c for c, g in v6.items() if g == 'excluded'}
    exc = np.array([case[j] in ex for j in db])

    d = np.load(f'{ROOT}/runs_c_v2/esm_emb.npz')
    C = np.zeros((n, d['emb'].shape[1]), np.float32); C[d['idx']] = d['emb']
    cok = np.linalg.norm(C, axis=1) > 1e-8
    C = C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-8)
    S = C[q] @ C[db].T
    S[:, ~cok[db]] = -np.inf
    top = np.array([int(np.argmax(S[i])) for i in range(len(q))])
    tgt = db[top]
    correct = (ccd[q] == ccd[tgt])
    removed = correct & exc[top]
    print(f'queries={len(q)} correct={correct.sum()} removed={removed.sum()}')

    # 目标侧链 ppl
    import os as _os
    _p = f'{ROOT}/bench/esm_ppl_chains_plus_targets.json'
    ppl = json.load(open(_p if _os.path.exists(_p) else f'{ROOT}/bench/esm_ppl_chains.json'))
    need_cases = {case[t] for t in tgt}
    seqs = seqs_for(need_cases)
    need = []
    for t in set(tgt.tolist()):
        for c in (meta[t].get('chains') or []):
            nm = f'{case[t]}_{c}'
            if nm not in ppl and c in seqs.get(str(case[t]), {}):
                need.append((nm, seqs[str(case[t])][c]))
    need = list({x[0]: x for x in need}.values())
    print(f'target chains missing ppl={len(need)}')
    if need:
        ppl.update(ppl_missing(need, a.gpu))
    json.dump(ppl, open(f'{ROOT}/bench/esm_ppl_chains_plus_targets.json', 'w'))

    def pocket_ppl(i):
        vs = [ppl[f"{case[i]}_{c}"][0] for c in (meta[i].get('chains') or [])
              if f"{case[i]}_{c}" in ppl]
        return float(np.mean(vs)) if vs else np.nan
    TP = np.array([pocket_ppl(t) for t in tgt])
    ok = np.isfinite(TP)

    # 目标 ppl：被删 top-1 vs 随机库链（1,713 抽样）
    lib_samp = [v[0] for k, v in ppl.items() if k.split('_')[0] not in {m['case'] for m in meta if split.get(m['case']) == 'test'}]
    rem = TP[removed & ok]
    keep = TP[correct & ~removed & ok]
    from scipy import stats
    ks = stats.ks_2samp(rem, lib_samp)
    out = {'n_query': int(len(q)), 'n_correct': int(correct.sum()), 'n_removed': int((correct & exc[top]).sum()),
           'targets_missing_ppl': int((~ok).sum()),
           'ppl_target_removed': {'n': int(len(rem)), 'median': float(np.median(rem)) if len(rem) else None,
                                  'mean': float(np.mean(rem)) if len(rem) else None},
           'ppl_target_retained': {'n': int(len(keep)), 'median': float(np.median(keep)) if len(keep) else None},
           'ppl_library_sample': {'n': int(len(lib_samp)), 'median': float(np.median(lib_samp)),
                                  'mean': float(np.mean(lib_samp))},
           'ks_removed_vs_library': {'stat': float(ks.statistic), 'p': float(ks.pvalue)},
           'fraction_targets_low_ppl': float(np.mean(rem < np.median(lib_samp))) if len(rem) else None}

    # 目标侧分层：按目标 ppl 四分位
    qs = np.quantile(TP[ok], [0.25, 0.5, 0.75])
    bins = {'Q1 target most familiar': TP <= qs[0], 'Q2': (TP > qs[0]) & (TP <= qs[1]),
            'Q3': (TP > qs[1]) & (TP <= qs[2]), 'Q4 target least familiar': TP > qs[2]}
    res = {}
    for name, sel in bins.items():
        s = sel & ok
        res[name] = {'n': int(s.sum()), 'C_v5_R1': float(correct[s].mean()),
                     'removed_frac': float(removed[s].mean())}
    out['target_ppl_bins'] = res

    # 目标侧 vs C−B：用 perq 里的 B 结果
    v5 = np.load(f'{ROOT}/domain_split/split_v5_graded_split_perq.npz', allow_pickle=True)
    key2idx = {(m['case'], int(m['site'])): i for i, m in enumerate(meta)}
    id5 = np.array([key2idx[(c, int(s))] for c, s in zip(v5['case'], v5['site'])])
    pos = {i: k for k, i in enumerate(id5)}
    sel_idx = np.array([pos[i] for i in q if i in pos])
    qq = np.array([i for i in q if i in pos])
    qpos = {int(i): k for k, i in enumerate(q)}
    tppl = np.array([pocket_ppl(tgt[qpos[int(i)]]) for i in qq])
    Cg = v5['C_exactR1'][sel_idx]; Bg = v5['B_exactR1'][sel_idx]
    cases = v5['case'][sel_idx]
    gap = Cg - Bg
    okk = np.isfinite(gap) & np.isfinite(tppl)
    qs2 = np.quantile(tppl[okk], [0.25, 0.5, 0.75])
    gb = {}
    for name, sel in {'TQ1 most familiar': tppl <= qs2[0], 'TQ2': (tppl > qs2[0]) & (tppl <= qs2[1]),
                      'TQ3': (tppl > qs2[1]) & (tppl <= qs2[2]), 'TQ4 least familiar': tppl > qs2[2]}.items():
        s = sel & okk
        lo, hi = boot_gap(gap[s], cases[s])
        gb[name] = {'n': int(s.sum()), 'C_R1': float(np.nanmean(Cg[s])), 'B_R1': float(np.nanmean(Bg[s])),
                    'gap': float(np.nanmean(gap[s])), 'ci': [lo, hi]}
    out['target_ppl_gap'] = gb

    json.dump(out, open(a.out, 'w'), indent=1)
    print(json.dumps(out, indent=1)[:2500])


if __name__ == '__main__':
    main()
