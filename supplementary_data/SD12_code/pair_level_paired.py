#!/usr/bin/env python3
"""A8: make the 51% vs 8-14% comparison denominator-fair.

Reported pair-level rate = P(answer is a near-duplicate | the method answers correctly), so C and B have
different denominators (their own correct sets). Here we add:
  (a) the same quantity restricted to queries both methods answer correctly (paired),
  (b) the unconditional rate P(query's top-1 is a near-duplicate of that query), with the full query set as
      the denominator for every method,
with query-case cluster bootstrap CIs.
"""
import json
import os, sys
import numpy as np
from collections import Counter, defaultdict
import torch

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '1')
R = '.'
sys.path.insert(0, R); sys.path.insert(0, f'{R}/domain_split')
from eval_v3_cross import l2n
from train_pointnet import PocketNet, collate
import descriptor_eval as DE

meta = json.load(open(f'{R}/data10k_geo2/pockets_meta.json'))['meta']
ccd = np.array([m['ccd'] or 'NA' for m in meta]); case = np.array([m['case'] for m in meta])
v5 = json.load(open(f'{R}/domain_split/split_v5.json'))
grp = np.array([v5[m['case']] for m in meta])
db = np.where(grp != 'test')[0]
cnt = Counter(ccd[j] for j in db)
q = np.array([i for i in np.where(grp == 'test')[0] if cnt[ccd[i]] >= 2])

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

d = np.load(f'{R}/runs_c_v2/esm_emb.npz')
C = np.zeros((len(meta), d['emb'].shape[1]), np.float32); C[d['idx']] = d['emb']
C = l2n(C)
coords, feats, rid = DE.load_lists(f'{R}/data10k_geo2')
def bembed(ckpt):
    m = PocketNet(in_dim=feats[0].shape[1]).cuda(); m.load_state_dict(torch.load(ckpt)); m.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(meta), 256):
            idx = list(range(s, min(s + 256, len(meta))))
            x, mm = collate([(coords[i], feats[i]) for i in idx])
            out.append(m(x.cuda(), mm.cuda()).cpu().numpy())
    return l2n(np.vstack(out))

def analyse(E, tag):
    S = E[q] @ E[db].T; top = np.argmax(S, 1)
    correct = ccd[q] == ccd[db[top]]
    nd = np.array([pair_tm(q[i], db[top[i]]) >= 0.7 for i in range(len(q))])
    return dict(tag=tag, correct=correct, nd=nd, top=top)

arms = [analyse(C, 'C')]
for s, ck in ((17, 'runs_b_geo2/pointnet.pt'), (23, 'runs_b_geo2_s23/pointnet.pt'), (29, 'runs_b_geo2_s29/pointnet.pt')):
    arms.append(analyse(bembed(ck), f'B_s{s}'))

def ci(mask_vals, cases, nb=2000, seed=0):
    u = np.unique(cases); rng = np.random.default_rng(seed); idx = {c: np.where(cases == c)[0] for c in u}
    bs = []
    for _ in range(nb):
        pick = rng.choice(u, len(u))
        bs.append(np.concatenate([mask_vals[idx[c]] for c in pick]).mean())
    return [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]

out = {}
qc = case[q]
for a in arms:
    cor, nd = a['correct'], a['nd']
    r_all = nd[cor].mean() if cor.any() else None
    r_uncond = nd.mean()
    out[a['tag']] = dict(n_correct=int(cor.sum()), rate_given_correct=round(float(r_all), 3),
                         ci_given_correct=ci(nd[cor], qc[cor]),
                         unconditional=round(float(r_uncond), 3), ci_uncond=ci(nd, qc))
    print(a['tag'], out[a['tag']], flush=True)

# paired: queries correct under C and under each B seed
for a in arms[1:]:
    both = arms[0]['correct'] & a['correct']
    for name, arm in (('C', arms[0]), (a['tag'], a)):
        v = arm['nd'][both]
        out.setdefault('paired', {}).setdefault(a['tag'], {})[name] = dict(
            n=int(both.sum()), rate=round(float(v.mean()), 3), ci=ci(v, qc[both]),
            n_nd=int(v.sum()))
    print('paired', a['tag'], out['paired'][a['tag']], flush=True)

json.dump(out, open(f'{R}/bench/pair_level_paired.json', 'w'), indent=1)
print('saved bench/pair_level_paired.json')
