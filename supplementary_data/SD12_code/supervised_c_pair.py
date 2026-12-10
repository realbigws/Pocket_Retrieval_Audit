#!/usr/bin/env python3
"""Supervised C (frozen ESM + SupCon head): pair-level conditional rates.

Same head/objective as bench/supervised_c.py, but also reports, among correct top-1,
the fraction whose target is a near-duplicate OF THAT QUERY (TM>=0.7 / >=0.5), with
query-case cluster bootstrap. Use: python bench/supervised_c_pair.py [--gpu 1]
"""
import argparse, json, sys, numpy as np
from collections import Counter, defaultdict
import torch, torch.nn as nn, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument('--gpu', default='1')
ap.add_argument('--out', default='bench/supervised_c_pair.json')
a = ap.parse_args()
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', a.gpu)

R = '.'
meta = json.load(open(f'{R}/data10k_geo2/pockets_meta.json'))['meta']
ccd = np.array([m['ccd'] or 'NA' for m in meta]); case = np.array([m['case'] for m in meta])
ccd_code = np.unique(ccd, return_inverse=True)[1]; case_code = np.unique(case, return_inverse=True)[1]
d = np.load(f'{R}/runs_c_v2/esm_emb.npz')
X = np.zeros((len(meta), d['emb'].shape[1]), np.float32); X[d['idx']] = d['emb']
X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)

tm = defaultdict(float)
for ln in open(f'{R}/tmp_chains_tm.m8'):
    f = ln.rstrip().split('\t')
    if len(f) < 3: continue
    try: v = float(f[2])
    except ValueError: continue
    tm[(f[0], f[1])] = max(tm.get((f[0], f[1]), 0.0), v)

def pair_tm(i, j):
    best = 0.0
    for c1 in (meta[i].get('chains') or []):
        for c2 in (meta[j].get('chains') or []):
            k1, k2 = f'{case[i]}_{c1}', f'{case[j]}_{c2}'
            best = max(best, tm.get((k1, k2), 0.0), tm.get((k2, k1), 0.0))
    return best

dev = 'cuda'
class Head(nn.Module):
    def __init__(self, dim):
        super().__init__(); self.net = nn.Sequential(nn.Linear(dim, 256), nn.ReLU(), nn.Linear(256, 128))
    def forward(self, x): return F.normalize(self.net(x), dim=-1)

def train(split, seed=17, epochs=80):
    grp = np.array([split[m['case']] for m in meta])
    tr = np.where(np.isin(grp, ['train', 'val']))[0]
    torch.manual_seed(seed); np.random.seed(seed)
    head = Head(X.shape[1]).to(dev); opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    Xt = torch.tensor(X, device=dev)
    for ep in range(epochs):
        perm = np.random.permutation(tr)
        for s in range(0, len(perm), 256):
            idx = perm[s:s + 256]
            if len(idx) < 8: continue
            z = head(Xt[idx])
            c = torch.tensor(ccd_code[idx], device=dev); cs = torch.tensor(case_code[idx], device=dev)
            logits = (z @ z.T) / 0.1
            same = (c[:, None] == c[None, :]) & (cs[:, None] != cs[None, :])
            logits = logits.masked_fill(torch.eye(len(idx), dtype=torch.bool, device=dev), -1e9)
            logp = logits - torch.logsumexp(logits, dim=1, keepdim=True)
            pos = same.float(); keep = pos.sum(1) > 0
            if keep.any():
                loss = (-(logp * pos).sum(1) / pos.sum(1).clamp(min=1))[keep].mean()
                opt.zero_grad(); loss.backward(); opt.step()
    return head

def evaluate(head, split, ex):
    grp = np.array([split[m['case']] for m in meta])
    db = np.where(np.isin(grp, ['train', 'val']))[0]
    cnt = Counter(ccd[j] for j in db)
    q = np.array([i for i in np.where(grp == 'test')[0] if cnt[ccd[i]] >= 2])
    with torch.no_grad():
        Z = head(torch.tensor(X, device=dev)).cpu().numpy()
    S = Z[q] @ Z[db].T; top = np.argmax(S, 1)
    correct = (ccd[q] == ccd[db[top]])
    rel = (ccd[q][:, None] == ccd[db][None, :])
    aucs = []
    for i in range(len(q)):
        o = np.argsort(-S[i]); r = rel[i][o]
        npos = int(r.sum()); nneg = len(r) - npos
        if npos and nneg:
            desc = np.where(r)[0] + 1; asc = len(r) - desc + 1
            aucs.append((asc.sum() - npos * (npos + 1) / 2) / (npos * nneg))
    r07, r05, cases, inE = [], [], [], []
    for i in np.where(correct)[0]:
        t = db[top[i]]; v = pair_tm(q[i], t)
        cases.append(case[q[i]]); r07.append(v >= 0.7); r05.append(v >= 0.5); inE.append(case[t] in ex)
    cases = np.array(cases); r07 = np.array(r07); r05 = np.array(r05); inE = np.array(inE)
    def ci(x, seed=0):
        if len(x) == 0: return [None, None]
        u = np.unique(cases); idx = {c: np.where(cases == c)[0] for c in u}
        rng = np.random.default_rng(seed); bs = []
        for _ in range(2000):
            pick = rng.choice(u, len(u))
            bs.append(np.concatenate([x[idx[c]] for c in pick]).mean())
        return [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]
    return dict(n=int(len(q)), R1=round(float(correct.mean()), 4), AUC=round(float(np.mean(aucs)), 4),
                n_correct=int(correct.sum()),
                pair_tm07=round(float(r07.mean()), 3) if len(r07) else None, ci07=ci(r07),
                pair_tm05=round(float(r05.mean()), 3) if len(r05) else None, ci05=ci(r05),
                case_level=round(float(inE.mean()), 3) if len(inE) else None, ci_case=ci(inE),
                target_chains=int(len(set(db[top[correct]]))))

out = {}
for sp, tag in ((f'{R}/domain_split/split_v5.json', 'v5'), (f'{R}/domain_split/split_v6.json', 'v6')):
    split = json.load(open(sp))
    ex = ({c for c, g in split.items() if g == 'excluded'} if tag == 'v6' else set())
    for seed in (17, 23, 29):
        print(f'== supervised C {tag} seed {seed}', flush=True)
        h = train(split, seed=seed)
        r = evaluate(h, split, ex); r['split'] = tag; r['seed'] = seed
        print(r, flush=True)
        out[f'{tag}_s{seed}'] = r
        json.dump(out, open(a.out, 'w'), indent=1)
print('saved', a.out)
