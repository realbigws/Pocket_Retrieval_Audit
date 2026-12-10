#!/usr/bin/env python3
"""Why does supervised C lose ~9 points at v6 while its pair-level near-duplicate rate is ~1%?

Decomposes the supervised-C drop into
  (a) library shift: v5-trained head evaluated on the v6 library (no retraining), and
  (b) training shift: head retrained on v6's train/val, evaluated on the v6 library,
plus diagnostics: same-CCD candidates lost, pair_tm coverage, mask TM>=0.7, druglike R@1.
"""
import json
import os, sys, numpy as np
from collections import Counter, defaultdict
import torch, torch.nn as nn, torch.nn.functional as F

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '1')
R = '.'
meta = json.load(open(f'{R}/data10k_geo2/pockets_meta.json'))['meta']
ccd = np.array([m['ccd'] or 'NA' for m in meta]); case = np.array([m['case'] for m in meta])
cls = np.array([m.get('cls') or 'NA' for m in meta])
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
print('tm entries', len(tm), flush=True)

def pair_tm(i, j):
    best = 0.0; hit = False
    for c1 in (meta[i].get('chains') or []):
        for c2 in (meta[j].get('chains') or []):
            k1, k2 = f'{case[i]}_{c1}', f'{case[j]}_{c2}'
            for k in ((k1, k2), (k2, k1)):
                if k in tm:
                    hit = True; best = max(best, tm[k])
    return best, hit

class Head(nn.Module):
    def __init__(self, dim):
        super().__init__(); self.net = nn.Sequential(nn.Linear(dim, 256), nn.ReLU(), nn.Linear(256, 128))
    def forward(self, x): return F.normalize(self.net(x), dim=-1)

def train(grp, tr, seed=17, epochs=80):
    torch.manual_seed(seed); np.random.seed(seed)
    head = Head(X.shape[1]).cuda(); opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    Xt = torch.tensor(X, device='cuda')
    for ep in range(epochs):
        perm = np.random.permutation(tr)
        for s in range(0, len(perm), 256):
            idx = perm[s:s + 256]
            if len(idx) < 8: continue
            z = head(Xt[idx])
            c = torch.tensor(ccd_code[idx], device='cuda'); cs = torch.tensor(case_code[idx], device='cuda')
            logits = (z @ z.T) / 0.1
            same = (c[:, None] == c[None, :]) & (cs[:, None] != cs[None, :])
            logits = logits.masked_fill(torch.eye(len(idx), dtype=torch.bool, device='cuda'), -1e9)
            logp = logits - torch.logsumexp(logits, dim=1, keepdim=True)
            pos = same.float(); keep = pos.sum(1) > 0
            if keep.any():
                loss = (-(logp * pos).sum(1) / pos.sum(1).clamp(min=1))[keep].mean()
                opt.zero_grad(); loss.backward(); opt.step()
    return head

def evaluate(head, split, tag, mask07=False):
    grp = np.array([split[m['case']] for m in meta])
    db = np.where(np.isin(grp, ['train', 'val']))[0]
    cnt = Counter(ccd[j] for j in db)
    q = np.array([i for i in np.where(grp == 'test')[0] if cnt[ccd[i]] >= 2])
    with torch.no_grad():
        Z = head(torch.tensor(X, device='cuda')).cpu().numpy()
    S = Z[q] @ Z[db].T
    masked = np.zeros(S.shape, dtype=bool)
    if mask07:
        for a, i in enumerate(q):
            for b, j in enumerate(db):
                if ccd[j] == ccd[i]:
                    v, _ = pair_tm(i, j)
                    if v >= 0.7:
                        masked[a, b] = True; S[a, b] = -np.inf
    top = np.argmax(S, 1)
    correct = ccd[q] == ccd[db[top]]
    rel = ccd[q][:, None] == ccd[db][None, :]
    aucs = []
    for i in range(len(q)):
        o = np.argsort(-S[i])
        # masked candidates are not part of the candidate set for this query (same convention as
        # eval_struct_mask.py: rel = ... & ~leak); keeping them as positives with -inf would drive AUC down
        n_valid = int((~masked[i]).sum())
        r = rel[i][o][:n_valid]
        npos = int(r.sum()); nneg = len(r) - npos
        if npos and nneg:
            desc = np.where(r)[0] + 1; asc = len(r) - desc + 1
            aucs.append((asc.sum() - npos * (npos + 1) / 2) / (npos * nneg))
    # pair-level TM of correct answers + coverage
    v07 = []; v05 = []; hit_frac = []
    for a in np.where(correct)[0]:
        v, hit = pair_tm(q[a], db[top[a]])
        v07.append(v >= 0.7); v05.append(v >= 0.5); hit_frac.append(hit)
    m = correct & (cls[q] == 'druglike')
    res = dict(tag=tag, n_query=int(len(q)), db=int(len(db)), n_correct=int(correct.sum()),
               R1=round(float(correct.mean()), 4), AUC=round(float(np.mean(aucs)), 4),
               pair_tm07=round(float(np.mean(v07)), 3) if v07 else None,
               pair_tm05=round(float(np.mean(v05)), 3) if v05 else None,
               pair_tm_hit=round(float(np.mean(hit_frac)), 3) if hit_frac else None,
               druglike_n=int(m.sum()), druglike_R1=round(float(m.sum() / max((cls[q] == 'druglike').sum(), 1)), 4))
    print(res, flush=True)
    return res, q, db, top, correct

v5 = json.load(open(f'{R}/domain_split/split_v5.json'))
v6 = json.load(open(f'{R}/domain_split/split_v6.json'))
g5 = np.array([v5[m['case']] for m in meta]); g6 = np.array([v6[m['case']] for m in meta])
tr5 = np.where(np.isin(g5, ['train', 'val']))[0]
tr6 = np.where(np.isin(g6, ['train', 'val']))[0]
print('train pockets v5', len(tr5), 'v6', len(tr6), flush=True)

h5 = train(g5, tr5, seed=17)
out = []
r1, q, db, top, correct = evaluate(h5, v5, 'v5-head / v5-lib')
out.append(r1)
out.append(evaluate(h5, v6, 'v5-head / v6-lib')[0])
out.append(evaluate(h5, v5, 'v5-head / v5-lib + mask0.7', mask07=True)[0])
h6 = train(g6, tr6, seed=17)
out.append(evaluate(h6, v6, 'v6-head / v6-lib')[0])

# mechanism: how many v5-correct queries lose all same-CCD candidates in v6?
db6 = np.where(np.isin(g6, ['train', 'val']))[0]
pos5 = Counter(ccd[j] for j in db)
pos6 = Counter(ccd[j] for j in db6)
qc = q[correct]
lost_all = sum(1 for i in qc if pos6[ccd[i]] == 0)
lost_some = sum(1 for i in qc if 0 < pos6[ccd[i]] < pos5[ccd[i]])
print('v5-correct queries losing all same-CCD candidates at v6:', lost_all, 'losing some:', lost_some, 'of', len(qc), flush=True)
json.dump(dict(runs=out, lost_all=int(lost_all), lost_some=int(lost_some), n_v5_correct=int(len(qc)),
               train_pockets=[int(len(tr5)), int(len(tr6))]),
          open(f'{R}/bench/supervised_c_v6_decomp.json', 'w'), indent=1)
