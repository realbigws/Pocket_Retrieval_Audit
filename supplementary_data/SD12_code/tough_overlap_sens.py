#!/usr/bin/env python3
"""Sensitivity of full TOUGH-M1 AUC to chains that are byte-identical to a B training chain.

A TOUGH chain `1lkxD` is "overlapping" if case 1lkx is a B train/val case AND chain D is one of the
chains of that case in the corpus. Pairs with either endpoint in that set are dropped and the AUCs recomputed.
"""
import json
import os, sys, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'domain_split')
import descriptor_eval as DE
from eval_v3_cross import l2n

z = np.load('tough_feats.npz', allow_pickle=True)
names = list(z['names']); coords = list(z['coords']); feats = list(z['feats']); rid = list(z['rid'])
pos = {n: i for i, n in enumerate(names)}
A = l2n(np.vstack([DE.descriptor(coords[i], feats[i], rid[i]) for i in range(len(names))]))
Bz = np.load('tough_emb_b.npz', allow_pickle=True); Bn = list(Bz['names']); B = l2n(Bz['emb'])
Cz = np.load('tough_emb_c.npz', allow_pickle=True); Cn = list(Cz['names']); C = l2n(Cz['emb'])
comp = l2n(np.vstack([feats[i][:, :20].sum(0) for i in range(len(names))]).astype(np.float32))
natom = np.array([len(coords[i]) for i in range(len(names))], float)
idxB = {n: i for i, n in enumerate(Bn)}; idxC = {n: i for i, n in enumerate(Cn)}

def sc(k, i, j):
    if k == 'A': return float(A[i] @ A[j])
    if k == 'B': return float(B[idxB[names[i]]] @ B[idxB[names[j]]]) if names[i] in idxB and names[j] in idxB else np.nan
    if k == 'C': return float(C[idxC[names[i]]] @ C[idxC[names[j]]]) if names[i] in idxC and names[j] in idxC else np.nan
    if k == 'comp': return float(comp[i] @ comp[j])
    if k == 'natom': return min(natom[i], natom[j]) / max(natom[i], natom[j])

def load_unique(path, lab):
    out = []; seen = set()
    for ln in open(path):
        f = ln.split()
        if len(f) < 2: continue
        q, t = f[0], f[1]
        if (q, t) in seen: continue
        seen.add((q, t))
        if q in pos and t in pos: out.append((pos[q], pos[t], lab))
    return out

P = load_unique('tough/TOUGH-M1_positive.list', 1) + load_unique('tough/TOUGH-M1_negative.list', 0)
lab = np.array([x[2] for x in P]); qi = np.array([x[0] for x in P]); ti = np.array([x[1] for x in P])

meta = json.load(open('data10k_geo2/pockets_meta.json'))['meta']
v5 = json.load(open('domain_split/split_v5.json'))
tr = {m['case'] for m in meta if v5.get(m['case']) in ('train', 'val')}
chains = {}
for m in meta:
    if m['case'] in tr:
        chains.setdefault(m['case'], set()).update(m.get('chains') or [])
overlap = {f'{c}{ch}' for c, chs in chains.items() for ch in chs}
print('B train/val cases', len(tr), 'chains', len(overlap), flush=True)
inA = np.array([names[i] in overlap for i in qi]); inB = np.array([names[i] in overlap for i in ti])
drop = inA | inB
print('pairs', len(P), 'dropped', int(drop.sum()), f'({drop.mean()*100:.2f}%)', flush=True)

def auc(y, s):
    m = np.isfinite(s); y = y[m]; s = s[m]
    from scipy.stats import rankdata
    r = rankdata(s); p = y.sum(); n = len(y) - p
    return float((r[y == 1].sum() - p * (p + 1) / 2) / (p * n))

out = {}
for k in ('A', 'B', 'C', 'comp', 'natom'):
    s = np.array([sc(k, i, j) for i, j in zip(qi, ti)])
    full = auc(lab, s); filt = auc(lab[~drop], s[~drop])
    out[k] = dict(full=round(full, 4), filtered=round(filt, 4), n_filtered=int(np.isfinite(s[~drop]).sum()))
    print(k, out[k], flush=True)
json.dump(dict(overlap_chains=len(overlap), dropped_pairs=int(drop.sum()), results=out),
          open('bench/tough_overlap_sensitivity.json', 'w'), indent=1)
