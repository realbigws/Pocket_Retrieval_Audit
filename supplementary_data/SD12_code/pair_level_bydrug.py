#!/usr/bin/env python3
"""Pair-level near-duplicate rate stratified by ligand class (druglike vs other).

Compares unsupervised C with supervised C (seed 17) so that the 51% vs 8-14% claim
is not confounded by which query classes each method solves.
"""
import json
import os, numpy as np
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
ok = np.linalg.norm(X, axis=1) > 1e-8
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

class Head(nn.Module):
    def __init__(self, dim):
        super().__init__(); self.net = nn.Sequential(nn.Linear(dim, 256), nn.ReLU(), nn.Linear(256, 128))
    def forward(self, x): return F.normalize(self.net(x), dim=-1)

split = json.load(open(f'{R}/domain_split/split_v5.json'))
v6 = json.load(open(f'{R}/domain_split/split_v6.json'))
grp = np.array([split[m['case']] for m in meta])
ex = {c for c, g in v6.items() if g == 'excluded'}
db = np.where(grp != 'test')[0]
cnt = Counter(ccd[j] for j in db)
q = np.array([i for i in np.where(grp == 'test')[0] if cnt[ccd[i]] >= 2])

seed = 17
tr = np.where(np.isin(grp, ['train', 'val']))[0]
torch.manual_seed(seed); np.random.seed(seed)
head = Head(X.shape[1]).cuda(); opt = torch.optim.Adam(head.parameters(), lr=1e-3)
Xt = torch.tensor(X, device='cuda')
for ep in range(80):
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
with torch.no_grad():
    ZS = head(torch.tensor(X, device='cuda')).cpu().numpy()
ZS[~ok] = 0

RES = {}
def run(E, tag):
    S = E[q] @ E[db].T
    top = np.argmax(S, 1)
    correct = np.array([ccd[q[i]] == ccd[db[top[i]]] for i in range(len(q))])
    print(f'[{tag}] correct {correct.sum()}', flush=True)
    RES[tag] = {'n_correct': int(correct.sum()), 'classes': {str(k): int(v) for k, v in Counter(cls[q[np.where(correct)[0]]]).items()}, 'strata': {}}
    for lab, mask in (('druglike', cls[q] == 'druglike'), ('non-druglike', cls[q] != 'druglike')):
        idx = np.where(correct & mask)[0]
        if len(idx) == 0:
            print(f'  {lab}: n=0'); continue
        v07 = np.array([pair_tm(q[i], db[top[i]]) >= 0.7 for i in idx])
        v05 = np.array([pair_tm(q[i], db[top[i]]) >= 0.5 for i in idx])
        inex = np.array([case[db[top[i]]] in ex for i in idx])
        print(f'  {lab}: n_correct {len(idx)}, tm>=0.7 {v07.mean():.3f}, tm>=0.5 {v05.mean():.3f}, '
              f'target case excluded {inex.mean():.3f}', flush=True)
        RES[tag]['strata'][lab] = {'n_correct': int(len(idx)), 'pair_tm07': round(float(v07.mean()), 3),
                                   'pair_tm05': round(float(v05.mean()), 3),
                                   'target_case_excluded': round(float(inex.mean()), 3)}
    # per-CCD composition of correct answers
    print('  classes of correct:', dict(Counter(cls[q[np.where(correct)[0]]])), flush=True)

run(X, 'unsup C v5')
# B (seed 17) for the same class stratification
import sys
sys.path.insert(0, R); sys.path.insert(0, f'{R}/domain_split')
import descriptor_eval as DE
from train_pointnet import PocketNet, collate
coords_l, feats_l, rid_l = DE.load_lists(f'{R}/data10k_geo2')
bm = PocketNet(in_dim=feats_l[0].shape[1]).cuda()
bm.load_state_dict(torch.load(f'{R}/runs_b_geo2/pointnet.pt')); bm.eval()
emb = []
with torch.no_grad():
    for s0 in range(0, len(meta), 256):
        idx = list(range(s0, min(s0 + 256, len(meta))))
        x, mm = collate([(coords_l[i], feats_l[i]) for i in idx])
        emb.append(bm(x.cuda(), mm.cuda()).cpu().numpy())
EB = np.vstack(emb); EB = EB / np.maximum(np.linalg.norm(EB, axis=1, keepdims=True), 1e-8)
run(EB, 'B s17 v5')
json.dump(RES, open('bench/pair_level_byclass.json', 'w'), indent=1)
print('saved bench/pair_level_byclass.json')
run(ZS, 'supervised C v5 seed17')
