#!/usr/bin/env python3
"""R3: repeat the size-matched 238-case random drop 10 times (seed 17 training) to estimate
the variance of the *deletion draw*, not just the training seed.

Each draw: drop 238 random v5-train cases (same count removed by v6), retrain B (80 ep, ~60 s),
evaluate R@1 on the v6 library.
"""
import json
import os, subprocess, sys
import numpy as np
import torch
from collections import Counter

R = os.environ.get('PROJECT', os.getcwd())
PY = os.environ.get('PY', 'python3')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
os.chdir(R)
sys.path.insert(0, R); sys.path.insert(0, f'{R}/domain_split')
from eval_v3_cross import l2n
from train_pointnet import PocketNet, collate
import descriptor_eval as DE

meta = json.load(open('data10k_geo2/pockets_meta.json'))['meta']
ccd = np.array([m['ccd'] or 'NA' for m in meta])
v5 = json.load(open('domain_split/split_v5.json'))
v6 = json.load(open('domain_split/split_v6.json'))
tr5 = sorted(c for c, g in v5.items() if g == 'train')
grp = np.array([v6[m['case']] for m in meta])
db = np.where(np.isin(grp, ['train', 'val']))[0]
cnt = Counter(ccd[j] for j in db)
q = np.array([i for i in np.where(grp == 'test')[0] if cnt[ccd[i]] >= 2])
coords, feats, rid = DE.load_lists('data10k_geo2')

def r1(ckpt):
    m = PocketNet(in_dim=feats[0].shape[1]).cuda(); m.load_state_dict(torch.load(ckpt)); m.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(meta), 256):
            idx = list(range(s, min(s + 256, len(meta))))
            x, mm = collate([(coords[i], feats[i]) for i in idx])
            out.append(m(x.cuda(), mm.cuda()).cpu().numpy())
    E = l2n(np.vstack(out))
    S = E[q] @ E[db].T; top = np.argmax(S, 1)
    return float((ccd[q] == ccd[db[top]]).mean())

res = []
os.makedirs(os.path.join(R, 'bench'), exist_ok=True)
for draw in range(1, 11):
    rng = np.random.default_rng(2000 + draw)
    drop = set(rng.choice(tr5, 238, replace=False).tolist())
    split = dict(v5)
    for c in drop:
        split[c] = 'dropped'
    sp = f'domain_split/split_v5_ctrl238_d{draw}.json'
    json.dump(split, open(sp, 'w'), indent=1)
    out = f'runs_b_ctrl238_d{draw}_s17'
    cmd = [PY, '-u', 'train_pointnet.py', '--data', 'data10k_geo2', '--out', out, '--split', sp,
           '--epochs', '80', '--seed', '17', '--gpu', '0']
    rc = subprocess.call(cmd, stdout=open(os.path.join(R, 'bench', f'ctrl_draw{draw}.log'), 'w'), stderr=subprocess.STDOUT)
    if rc != 0:
        print(f'draw {draw}: train rc={rc}', flush=True); continue
    v = r1(f'{out}/pointnet.pt')
    res.append(v)
    print(f'draw {draw}: R@1 {v:.4f}', flush=True)
    json.dump({'draws': res, 'mean': float(np.mean(res)), 'sd': float(np.std(res, ddof=1)) if len(res) > 1 else None},
              open('bench/b_datloss_control_draws.json', 'w'), indent=1)
print('summary', np.mean(res), np.std(res, ddof=1))
