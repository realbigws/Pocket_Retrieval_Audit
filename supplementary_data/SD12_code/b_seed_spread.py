#!/usr/bin/env python3
"""R8：B 的三个 seed 在 v5/v6 库上的 R@1 与条件率。"""
import json
import os,sys,numpy as np
from collections import Counter
import torch
sys.path.insert(0,'.'); sys.path.insert(0,'domain_split')
import descriptor_eval as DE
from train_pointnet import PocketNet,collate
R='.'
meta=json.load(open(f'{R}/data10k_geo2/pockets_meta.json'))['meta']
v5=json.load(open(f'{R}/domain_split/split_v5.json')); v6=json.load(open(f'{R}/domain_split/split_v6.json'))
ccd=np.array([m['ccd'] or 'NA' for m in meta]); case=np.array([m['case'] for m in meta])
coords,feats,rid=DE.load_lists(f'{R}/data10k_geo2')
n=len(meta)
def embed(ckpt):
    m=PocketNet(in_dim=feats[0].shape[1]).cuda(); m.load_state_dict(torch.load(ckpt)); m.eval()
    out=[]
    with torch.no_grad():
        for s in range(0,n,256):
            idx=list(range(s,min(s+256,n)))
            x,mm=collate([(coords[i],feats[i]) for i in idx]); out.append(m(x.cuda(),mm.cuda()).cpu().numpy())
    E=np.vstack(out); return E/np.maximum(np.linalg.norm(E,axis=1,keepdims=True),1e-8)
def evaluate(E,split):
    grp=np.array([split[m['case']] for m in meta])
    db=np.where(np.isin(grp,['train','val']))[0]
    cnt=Counter(ccd[j] for j in db); q=np.array([i for i in np.where(grp=='test')[0] if cnt[ccd[i]]>=2])
    S=E[q]@E[db].T; top=np.argmax(S,axis=1)
    correct=(ccd[q]==ccd[db[top]]); ex={c for c,g in v6.items() if g=='excluded'}
    removed=correct & np.array([case[j] in ex for j in db[top]])
    return dict(n=int(len(q)),R1=round(float(correct.mean()),4),
                cond=round(float(removed.sum()/max(correct.sum(),1)),4),
                correct=int(correct.sum()),removed=int(removed.sum()))
res={'v5':{},'v6':{}}
for lib,split,ckpts in (('v5',v5,[('17',f'{R}/runs_b_geo2/pointnet.pt'),('23',f'{R}/runs_b_v5_s23/pointnet.pt'),('29',f'{R}/runs_b_v5_s29/pointnet.pt')]),
                        ('v6',v6,[('17',f'{R}/runs_b_geo2v6/pointnet.pt'),('23',f'{R}/runs_b_v6_s23/pointnet.pt'),('29',f'{R}/runs_b_v6_s29/pointnet.pt')])):
    for seed,ck in ckpts:
        E=embed(ck); r=evaluate(E,split); res[lib][seed]=r; print(lib,seed,r,flush=True)
for lib in res:
    r1=[res[lib][s]['R1'] for s in res[lib]]; co=[res[lib][s]['cond'] for s in res[lib]]
    print(lib,'R1 mean %.4f sd %.4f'%(np.mean(r1),np.std(r1,ddof=1)),'cond mean %.4f sd %.4f'%(np.mean(co),np.std(co,ddof=1)))
json.dump(res,open(f'{R}/bench/b_seed_spread.json','w'),indent=1)
