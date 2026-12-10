#!/usr/bin/env python3
"""P1c：ESM 预训练重叠通道的代理审计（伪困惑度分层）。

问题：C 用 ESM2-33-650M，其预训练语料（UniRef50，2021）可能包含本库的链。若语言模型"记住"了
这些序列，C 的相似度可能部分来自记忆，而不是口袋化学的泛化。

做法（代理，不是成员判定）：
  1) 对语料里 C 实际用到的每条链，用 ESM2-33-650M 算 masked-marginal 伪困惑度
     （每个位置单独 mask，取真实 token 的对数似然；按链长度归一）。
  2) 把链 ppl 汇总到口袋（该口袋 chains 的均值），按 query 的 ppl 四分位分层，
     比较 C 的 v5/v6 R@1、Δ 与 B（对照）。
判据（预注册，跑之前写死）：
  * 若 ESM 记忆是 C 的 v5 优势来源 → 低 ppl（"更熟"）四分位的 C v5 R@1 更高、Δ 更大，
    且高 ppl 四分位里 C 相对 B 的优势缩小/消失；
  * 若无单调趋势 → 该代理不支持 ESM 通道是主因（仍需 UniRef50 成员表才能完全排除）。

用法：
  python bench/esm_ppl_audit.py ppl   --gpu 1 --k 16 --batch 16
  python bench/esm_ppl_audit.py strat
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = '/ssdcache/kimi-local/dev/ps2_runs/ps2_surpass_20261104/pocket_search'
DS = '/ssdcache/kimi-local/dev/work/ps2_dataset_v2_polymer/train'
AA3 = {'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q', 'GLU': 'E',
       'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F',
       'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V', 'MSE': 'M',
       'SEC': 'U', 'PYL': 'O'}


def chains_of_corpus():
    """case -> {chain: seq}，与 esm_pocket_v2.py 完全同源（residue_map.csv，按出现顺序）。"""
    meta = json.load(open(f'{ROOT}/data10k_geo2/pockets_meta.json'))['meta']
    cases = sorted({m['case'] for m in meta})
    out = {}
    for c in cases:
        p = f'{DS}/{c}.residue_map.csv'
        try:
            rows = open(p).read().splitlines()[1:]
        except FileNotFoundError:
            continue
        ch = defaultdict(list)
        for row in rows:
            f = row.split(',')
            if len(f) < 4:
                continue
            ch[f[0]].append(AA3.get(f[3].strip(), 'X'))
        out[c] = {k: ''.join(v) for k, v in ch.items() if v}
    return meta, out


def phase_ppl(a):
    import torch
    import esm
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', a.gpu)
    dev = torch.device('cuda')
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = model.to(dev).eval()
    bc = alphabet.get_batch_converter()
    mask_idx = alphabet.mask_idx
    aa_idx = {aa: alphabet.get_idx(aa) for aa in 'ACDEFGHIKLMNPQRSTVWYX'}
    meta, chains = chains_of_corpus()
    want = None
    if a.query_only or a.lib_sample:
        split = json.load(open(f'{ROOT}/domain_split/split_v5.json'))
        qcases = {m['case'] for m in meta if split.get(m['case']) == 'test'}
        qch = {f"{m['case']}_{c}" for m in meta if m['case'] in qcases
               for c in (m.get('chains') or [])}
        rng = np.random.default_rng(17)
        allch = sorted(f'{c}_{ch}' for c, chs in chains.items() for ch in chs)
        lib = sorted(set(allch) - qch)
        samp = set(rng.choice(lib, size=min(a.lib_sample, len(lib)), replace=False)) if a.lib_sample else set()
        want = qch | samp
        print(f'query chains={len(qch)} lib sample={len(samp)}', flush=True)
    items = []
    for case, chs in chains.items():
        for ch, s in chs.items():
            name = f'{case}_{ch}'
            if want is not None and name not in want:
                continue
            s = s[:a.max_len]
            if len(s) >= 20:
                items.append((name, s))
    items.sort(key=lambda x: len(x[1]))
    if a.limit:
        items = items[:a.limit]
    print(f'chains={len(items)}', flush=True)
    out = {}
    K, B = a.k, a.batch
    with torch.inference_mode():
        for st in range(0, len(items), B):
            grp = items[st:st + B]
            _, _, toks = bc(grp)
            toks = toks.to(dev)
            mn = min(len(s) for _, s in grp)
            K2 = min(K, mn)
            pos = np.unique(np.linspace(0, mn - 1, K2).round().astype(int))
            tot = np.zeros(len(grp)); cnt = np.zeros(len(grp))
            for j in pos:
                t2 = toks.clone()
                t2[:, j + 1] = mask_idx
                lg = model(t2, repr_layers=[], return_contacts=False)['logits'][:, j + 1]
                lp = torch.log_softmax(lg.float(), dim=-1)
                tgt = torch.tensor([aa_idx.get(s[j], aa_idx['X']) for _, s in grp], device=dev)
                v = lp.gather(1, tgt[:, None]).squeeze(1).cpu().numpy()
                tot += v; cnt += 1
            for (name, s), t, n in zip(grp, tot, cnt):
                out[name] = [float(t / max(n, 1)), len(s)]
            if st % (B * 20) == 0:
                print(f'  {st}/{len(items)}', flush=True)
    suf = f'.limit{a.limit}' if a.limit else ''
    json.dump(out, open(f'{ROOT}/bench/esm_ppl_chains{suf}.json', 'w'))
    print('wrote bench/esm_ppl_chains.json', len(out))


def phase_strat():
    meta = json.load(open(f'{ROOT}/data10k_geo2/pockets_meta.json'))['meta']
    ppl = json.load(open(f'{ROOT}/bench/esm_ppl_chains.json'))
    key = {(m['case'], int(m['site'])): i for i, m in enumerate(meta)}

    def pocket_ppl(m):
        vs = [ppl[f"{m['case']}_{c}"][0] for c in (m.get('chains') or [])
              if f"{m['case']}_{c}" in ppl]
        return float(np.mean(vs)) if vs else np.nan

    P = np.array([pocket_ppl(m) for m in meta])

    def pocket_len(m):
        vs = [ppl[f"{m['case']}_{c}"][1] for c in (m.get('chains') or [])
              if f"{m['case']}_{c}" in ppl]
        return float(np.mean(vs)) if vs else np.nan
    LEN = np.array([pocket_len(m) for m in meta])

    def load(f):
        d = np.load(f, allow_pickle=True)
        idx = np.array([key[(c, int(s))] for c, s in zip(d['case'], d['site'])])
        out = {'idx': idx, 'case': d['case']}
        for m in ('A', 'B', 'C', 'BC'):
            out[m] = np.column_stack([d[f'{m}_exactR1'], d[f'{m}_exactAUC']])
        return out

    v5 = load(f'{ROOT}/domain_split/split_v5_graded_split_perq.npz')
    v6 = load(f'{ROOT}/domain_split/split_v6_bv6_graded_split_perq.npz')
    k6 = {i: j for j, i in enumerate(v6['idx'])}
    keep = [j for j, i in enumerate(v5['idx']) if i in k6]
    j5 = np.array(keep); j6 = np.array([k6[v5['idx'][j]] for j in keep])
    q = v5['idx'][j5]
    p = P[q]
    ln = LEN[q]
    ok = np.isfinite(p) & np.isfinite(v5['C'][j5, 0]) & np.isfinite(v6['C'][j6, 0])
    print(f'queries={len(q)} with ppl={int(ok.sum())}')

    cases = np.array(v5['case'])[j5]

    def boot_ci(d, cs, nb=2000, seed=0):
        ok = np.isfinite(d)
        d = d[ok]; cs = cs[ok]
        if len(d) < 20:
            return (np.nan, np.nan)
        u = np.unique(cs)
        sums = np.array([np.nansum(d[cs == c]) for c in u])
        cnt = np.array([np.isfinite(d[cs == c]).sum() for c in u], float)
        rng = np.random.default_rng(seed)
        pick = rng.integers(0, len(u), size=(nb, len(u)))
        bs = sums[pick].sum(1) / np.maximum(cnt[pick].sum(1), 1)
        return (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))

    def stats(sel):
        r = {}
        for m in ('B', 'C'):
            r[m] = dict(v5_R1=float(np.nanmean(v5[m][j5][sel, 0])),
                        v6_R1=float(np.nanmean(v6[m][j6][sel, 0])),
                        v5_AUC=float(np.nanmean(v5[m][j5][sel, 1])),
                        v6_AUC=float(np.nanmean(v6[m][j6][sel, 1])),
                        dR1=float(np.nanmean(v6[m][j6][sel, 0] - v5[m][j5][sel, 0])),
                        dAUC=float(np.nanmean(v6[m][j6][sel, 1] - v5[m][j5][sel, 1])))
            d = (v6[m][j6][sel, 0] - v5[m][j5][sel, 0])
            r[m]['dR1_ci'] = boot_ci(d, cases[sel])
        r['n'] = int(sel.sum())
        r['ppl_mean'] = float(np.nanmean(p[sel])) if sel.any() else np.nan
        r['len_mean'] = float(np.nanmean(LEN[q][sel])) if sel.any() else np.nan
        return r

    qs = np.quantile(p[ok], [0.25, 0.5, 0.75])
    bins = {'Q1 (most memorised, lowest ppl)': (p <= qs[0]),
            'Q2': (p > qs[0]) & (p <= qs[1]),
            'Q3': (p > qs[1]) & (p <= qs[2]),
            'Q4 (least memorised, highest ppl)': (p > qs[2])}
    res = {k: stats(v & ok) for k, v in bins.items()}
    res['all'] = stats(ok)
    def spear(a, b):
        a = a[np.isfinite(a) & np.isfinite(b)]; b = b[np.isfinite(a) & np.isfinite(b)]
        return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])
    sp_r1 = spear(p[ok], v5['C'][j5][ok, 0])
    lengths = np.array([ppl[f"{meta[i]['case']}_{c}"][1]
                        for i in q for c in (meta[i].get('chains') or [])[:1]
                        if f"{meta[i]['case']}_{c}" in ppl][:ok.sum()])
    # 长度分层 × ppl 二分：控制"长度→ppl"混杂
    lq = np.nanquantile(ln[ok], [1/3, 2/3])
    two = {}
    for li, (lab, msk) in enumerate([('short', ln <= lq[0]), ('mid', (ln > lq[0]) & (ln <= lq[1])), ('long', ln > lq[1])]):
        for pi, (plab, pmsk) in enumerate([('low-ppl', p <= np.nanmedian(p[ok])), ('high-ppl', p > np.nanmedian(p[ok]))]):
            sel = msk & pmsk & ok
            if sel.sum() < 30:
                continue
            two[f'{lab}|{plab}'] = dict(
                n=int(sel.sum()),
                C_v5=float(np.nanmean(v5['C'][j5][sel, 0])),
                B_v5=float(np.nanmean(v5['B'][j5][sel, 0])),
                C_v6=float(np.nanmean(v6['C'][j6][sel, 0])),
                gap=float(np.nanmean(v5['C'][j5][sel, 0] - v5['B'][j5][sel, 0])),
                dC=float(np.nanmean(v6['C'][j6][sel, 0] - v5['C'][j5][sel, 0])))
    out = {'quantiles': qs.tolist(), 'bins': res, 'length_ppl': two,
           'spearman_ppl_vs_C_v5_R1': sp_r1,
           'spearman_ppl_vs_len': spear(p[ok], ln[ok]),
           'n_queries': int(ok.sum()), 'n_chains': len(ppl)}
    json.dump(out, open(f'{ROOT}/bench/esm_ppl_strat.json', 'w'), indent=1)

    with open(f'{ROOT}/bench/esm_ppl_strat.md', 'w') as f:
        f.write('# P1c：ESM 伪困惑度分层（代理审计）\n\n')
        f.write(f'链 {len(ppl)} 条；query {int(ok.sum())} 个。'
                f'ppl 四分位阈值 {np.round(qs,3).tolist()}（越低=模型越"熟"）。\n\n')
        f.write('| 分层 | n | C v5 | C v6 | ΔC [95% CI] | B v5 | B v6 | ΔB [95% CI] | C−B (v5) |\n')
        f.write('|---|---:|---:|---:|---|---:|---:|---|---:|\n')
        for k, r in res.items():
            c, b = r['C'], r['B']
            f.write(f"| {k} | {r['n']} | {c['v5_R1']:.3f} | {c['v6_R1']:.3f} | "
                    f"{c['dR1']:+.3f} [{c['dR1_ci'][0]:+.3f},{c['dR1_ci'][1]:+.3f}] | "
                    f"{b['v5_R1']:.3f} | {b['v6_R1']:.3f} | "
                    f"{b['dR1']:+.3f} [{b['dR1_ci'][0]:+.3f},{b['dR1_ci'][1]:+.3f}] | "
                    f"{c['v5_R1']-b['v5_R1']:+.3f} |\n")
        f.write(f'\nSpearman(ppl, C v5 R@1) = {sp_r1:+.3f}；Spearman(ppl, chain length) = '
                f"{out['spearman_ppl_vs_len']:+.3f}\n\n")
        f.write('## 长度分层（控制"长度→ppl"混杂）：C−B (v5) 与 ΔC\n\n')
        f.write('| 长度 | ppl | n | C v5 | B v5 | C−B | C v6 | ΔC |\n|---|---|---:|---:|---:|---:|---:|---:|\n')
        for k, r in out['length_ppl'].items():
            f.write(f"| {k.split('|')[0]} | {k.split('|')[1]} | {r['n']} | {r['C_v5']:.3f} | "
                    f"{r['B_v5']:.3f} | {r['gap']:+.3f} | {r['C_v6']:.3f} | {r['dC']:+.3f} |\n")
    print(json.dumps(out, indent=1)[:1500])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=['ppl', 'strat'])
    ap.add_argument('--gpu', default='1')
    ap.add_argument('--k', type=int, default=16)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--query-only', action='store_true')
    ap.add_argument('--lib-sample', type=int, default=0)
    ap.add_argument('--max-len', type=int, default=512)
    a = ap.parse_args()
    phase_ppl(a) if a.phase == 'ppl' else phase_strat()
