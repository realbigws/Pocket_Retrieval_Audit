#!/usr/bin/env python3
"""A2 control: does B's post-control recovery come from de-contamination, or from removing 238 training cases?

Arms (all evaluated on the v6 library, 1,263 queries):
  v5-train (12,601 pockets, trained on v5)          -> the "pure re-ranking" arm  (.153)
  v6-train (11,934 pockets, de-contaminated)        -> the reported retrained arm (.170)
  ctrl238  (11,934 pockets: v5 train/val minus 238 randomly dropped TRAIN cases) -> this script
If ctrl238 ~ v6, the recovery is explained by training-set size / retraining per se;
if ctrl238 ~ v5, it is specific to removing the leaky cases.

Usage:
  python bench/b_datloss_control.py --seed 17 [--epochs 80] [--gpu 1] train
  python bench/b_datloss_control.py --seed 17 eval
"""
import argparse, json, os, subprocess, sys
import numpy as np
import torch

R = '/ssdcache/kimi-local/dev/ps2_runs/ps2_surpass_20261104/pocket_search'
PY = '/ssdcache/kimi-local/bioagent-main/tool/protenix/envs/protenix/bin/python'
ap = argparse.ArgumentParser()
ap.add_argument('cmd', choices=['train', 'eval'])
ap.add_argument('--seed', type=int, default=17)
ap.add_argument('--epochs', type=int, default=80)
ap.add_argument('--gpu', default='1')
a = ap.parse_args()
os.environ.setdefault('CUDA_VISIBLE_DEVICES', a.gpu)
os.chdir(R)

v5 = json.load(open('domain_split/split_v5.json'))
v6 = json.load(open('domain_split/split_v6.json'))
meta = json.load(open('data10k_geo2/pockets_meta.json'))['meta']
case = np.array([m['case'] for m in meta])
ccd = np.array([m['ccd'] or 'NA' for m in meta])
tr5 = sorted(c for c, g in v5.items() if g == 'train')
assert len(tr5) == 4232, len(tr5)
ctrl_path = f'domain_split/split_v5_ctrl238_s{a.seed}.json'
if a.cmd == 'train':
    rng = np.random.default_rng(1000 + a.seed)
    drop = set(rng.choice(tr5, 238, replace=False).tolist())
    ctrl = dict(v5)
    for c in drop:
        ctrl[c] = 'dropped'
    json.dump(ctrl, open(ctrl_path, 'w'), indent=1)
    print(f'control split: dropped {len(drop)} train cases -> {ctrl_path}', flush=True)
    cmd = [PY, '-u', 'train_pointnet.py', '--data', 'data10k_geo2', '--out', f'runs_b_ctrl238_s{a.seed}',
           '--split', ctrl_path, '--epochs', str(a.epochs), '--seed', str(a.seed), '--gpu', '0']
    print(' '.join(cmd), flush=True)
    sys.exit(subprocess.call(cmd))

# ---- eval on the v6 library ----
sys.path.insert(0, R); sys.path.insert(0, f'{R}/domain_split')
from eval_v3_cross import l2n
from train_pointnet import PocketNet, collate
import descriptor_eval as DE

def embed(ckpt):
    coords, feats, rid = DE.load_lists('data10k_geo2')
    m = PocketNet(in_dim=feats[0].shape[1]).cuda()
    m.load_state_dict(torch.load(ckpt)); m.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(meta), 256):
            idx = list(range(s, min(s + 256, len(meta))))
            x, mm = collate([(coords[i], feats[i]) for i in idx])
            out.append(m(x.cuda(), mm.cuda()).cpu().numpy())
    E = np.vstack(out)
    return l2n(E)

def evaluate(path, tag):
    E = embed(path)
    grp = np.array([v6[m['case']] for m in meta])
    db = np.where(np.isin(grp, ['train', 'val']))[0]
    from collections import Counter
    cnt = Counter(ccd[j] for j in db)
    q = np.array([i for i in np.where(grp == 'test')[0] if cnt[ccd[i]] >= 2])
    S = E[q] @ E[db].T; top = np.argmax(S, 1)
    correct = (ccd[q] == ccd[db[top]])
    rel = (ccd[q][:, None] == ccd[db][None, :])
    aucs = []
    for i in range(len(q)):
        o = np.argsort(-S[i]); r = rel[i][o]
        npos = int(r.sum()); nneg = len(r) - npos
        if npos and nneg:
            desc = np.where(r)[0] + 1; asc = len(r) - desc + 1
            aucs.append((asc.sum() - npos * (npos + 1) / 2) / (npos * nneg))
    return dict(tag=tag, ckpt=path, n_query=int(len(q)), db=int(len(db)),
                R1=round(float(correct.mean()), 4), AUC=round(float(np.mean(aucs)), 4),
                n_correct=int(correct.sum()))

rows = [evaluate(f'runs_b_ctrl238_s{a.seed}/pointnet.pt', f'ctrl238_s{a.seed}'),
        evaluate('runs_b_geo2/pointnet.pt', 'v5-train (reference)'),
        evaluate('runs_b_geo2v6/pointnet.pt', 'v6-train (reference)')]
for r in rows: print(r, flush=True)
out_path = 'bench/b_datloss_control.json'
old = json.load(open(out_path)) if os.path.exists(out_path) else {}
old[f's{a.seed}'] = rows
json.dump(old, open(out_path, 'w'), indent=1)
