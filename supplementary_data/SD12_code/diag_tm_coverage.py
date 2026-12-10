#!/usr/bin/env python3
"""TM-map coverage for correct answers of unsup C, B(seed17), supervised C; plus positive-pair counts v5 vs v6."""
import json
import os, numpy as np
from collections import Counter, defaultdict
import torch
os.environ.setdefault('CUDA_VISIBLE_DEVICES','1')
R='.'
meta=json.load(open(f'{R}/data10k_geo2/pockets_meta.json'))['meta']
ccd=np.array([m['ccd'] or 'NA' for m in meta]); case=np.array([m['case'] for m in meta])
cls=np.array([m.get('cls') or 'NA' for m in meta])
tm=defaultdict(float)
for ln in open(f'{R}/tmp_chains_tm.m8'):
    f=ln.rstrip().split('\t')
    if len(f)<3: continue
    try: v=float(f[2])
    except ValueError: continue
    tm[(f[0],f[1])]=max(tm.get((f[0],f[1]),0.0),v)
def pair_tm(i,j):
    best=0.0; hit=False
    for c1 in (meta[i].get('chains') or []):
        for c2 in (meta[j].get('chains') or []):
            k1,k2=f'{case[i]}_{c1}',f'{case[j]}_{c2}'
            for k in ((k1,k2),(k2,k1)):
                if k in tm: hit=True; best=max(best,tm[k])
    return best,hit
v5=json.load(open(f'{R}/domain_split/split_v5.json')); v6=json.load(open(f'{R}/domain_split/split_v6.json'))
g5=np.array([v5[m['case']] for m in meta]); g6=np.array([v6[m['case']] for m in meta])
db=np.where(g5!='test')[0]; cnt=Counter(ccd[j] for j in db)
q=np.array([i for i in np.where(g5=='test')[0] if cnt[ccd[i]]>=2])
d=np.load(f'{R}/runs_c_v2/esm_emb.npz')
C=np.zeros((len(meta),d['emb'].shape[1]),np.float32); C[d['idx']]=d['emb']
C=C/np.maximum(np.linalg.norm(C,axis=1,keepdims=True),1e-8)
def report(E,tag,valid=None):
    S=E[q]@E[db].T
    if valid is not None: S[:,~valid[db]]=-np.inf
    top=np.argmax(S,1); cor=ccd[q]==ccd[db[top]]
    hi=[]; hit=[]; vals=[]
    for a in np.where(cor)[0]:
        v,h=pair_tm(q[a], db[top[a]]); hi.append(v>=0.7); hit.append(h); vals.append(v)
    print(f'{tag}: correct {cor.sum()}, tm07 {np.mean(hi):.3f}, hit-rate {np.mean(hit):.3f}, median TM {np.median(vals):.3f}',flush=True)
report(C,'unsup C v5')
# B seed 17
import sys; sys.path.insert(0,R); sys.path.insert(0,f'{R}/domain_split')
import descriptor_eval as DE
from train_pointnet import PocketNet, collate
coords,feats,rid=DE.load_lists(f'{R}/data10k_geo2')
m=PocketNet(in_dim=feats[0].shape[1]).cuda(); m.load_state_dict(torch.load(f'{R}/runs_b_geo2/pointnet.pt')); m.eval()
out=[]
with torch.no_grad():
    for s in range(0,len(meta),256):
        idx=list(range(s,min(s+256,len(meta))))
        x,mm=collate([(coords[i],feats[i]) for i in idx]); out.append(m(x.cuda(),mm.cuda()).cpu().numpy())
EB=np.vstack(out); EB=EB/np.maximum(np.linalg.norm(EB,axis=1,keepdims=True),1e-8)
report(EB,'B s17 v5')
# positive pair counts (same CCD, different case) inside train/val pools
for tag,g in (('v5',g5),('v6',g6)):
    dbi=np.where(np.isin(g,['train','val']))[0]
    cnts=Counter()
    for j in dbi: cnts[ccd[j]]+=1
    pairs=sum(k*(k-1)//2 for k in cnts.values())  # upper bound incl same-case
    # exact cross-case count
    per=defaultdict(lambda: Counter())
    for j in dbi: per[ccd[j]][case[j]]+=1
    exact=0
    for c,cc in per.items():
        tot=sum(cc.values()); exact += (tot*tot - sum(x*x for x in cc.values()))//2
    print(f'{tag}: train/val pockets {len(dbi)}, distinct CCD {len(cnts)}, same-CCD positive pairs (cross-case) {exact}',flush=True)
