#!/usr/bin/env python3
"""V1：精确的 1→0 / 0→1 计数（同一模型，只改库；不含重训）。"""
import json,os,sys
import numpy as np
from collections import Counter
R='/ssdcache/kimi-local/dev/ps2_runs/ps2_surpass_20261104/pocket_search'
sys.path.insert(0,R); sys.path.insert(0,f'{R}/domain_split')
import descriptor_eval as DE
from eval_v3_cross import l2n
os.environ.setdefault('CUDA_VISIBLE_DEVICES','1')
meta=json.load(open(f'{R}/data10k_geo2/pockets_meta.json'))['meta']
split=json.load(open(f'{R}/domain_split/split_v5.json'))
v6=json.load(open(f'{R}/domain_split/split_v6.json'))
ccd=np.array([m['ccd'] or 'NA' for m in meta]); case=np.array([m['case'] for m in meta])
grp=np.array([split[m['case']] for m in meta]); db=np.where(grp!='test')[0]
cnt=Counter(ccd[db]); q=np.array([i for i in np.where(grp=='test')[0] if cnt.get(ccd[i],0)>=2])
ex={c for c,g in v6.items() if g=='excluded'}; exc=np.array([case[j] in ex for j in db])
coords,feats,rid=DE.load_lists(f'{R}/data10k_geo2')
A=l2n(np.vstack([DE.descriptor(coords[i],feats[i],rid[i]) for i in range(len(meta))]))
import torch
from train_pointnet import PocketNet,collate
model=PocketNet(in_dim=feats[0].shape[1]).cuda(); model.load_state_dict(torch.load(f'{R}/runs_b_geo2/pointnet.pt')); model.eval()
em=[]
with torch.no_grad():
    for s in range(0,len(meta),256):
        idx=list(range(s,min(s+256,len(meta))))
        x,m_=collate([(coords[i],feats[i]) for i in idx])
        em.append(model(x.cuda(),m_.cuda()).cpu().numpy())
B=l2n(np.vstack(em))
d=np.load(f'{R}/runs_c_v2/esm_emb.npz'); C=np.zeros((len(meta),d['emb'].shape[1]),np.float32); C[d['idx']]=d['emb']
cok=np.linalg.norm(C,axis=1)>1e-8
_tr=json.load(open(f'{R}/domain_split/pockets_c_trunc.json')); _fr=np.ones(len(meta),np.float32)
for _k,_v in _tr.items(): _fr[int(_k)]=_v['frac']
cok &= _fr>=0.8
C=l2n(C)
V={'A':A,'B':B,'C':C,'AB':l2n(np.hstack([A,B])),'BC':l2n(np.hstack([B,C]))}
out={}
for k,M in V.items():
    S=M[q]@M[db].T
    if k in ('C','BC'): S[:,~cok[db]]=-np.inf
    rel=(ccd[q][:,None]==ccd[db][None,:])
    valid=np.ones(len(q),bool)
    if k in ('C','BC'): valid=cok[q]
    v5=np.zeros(len(q),bool); v6b=np.zeros(len(q),bool)
    removed=0; nv=0
    for i in range(len(q)):
        if not valid[i]: continue
        nv+=1
        o=np.argsort(-S[i])
        if rel[i,o[0]]:
            v5[i]=True
            if exc[o[0]]: removed+=1
        # 删列后第一个存活候选
        for j in o:
            if not exc[j]:
                v6b[i]=True if rel[i,j] else False
                break
    l = v5&~v6b; g=~v5&v6b
    out[k]=dict(n=nv,v5_correct=int(v5.sum()),removed=removed,
                cond=removed/max(int(v5.sum()),1),
                v6_correct=int(v6b.sum()),loss=int(l.sum()),gain=int(g.sum()),
                net=int(v6b.sum())-int(v5.sum()))
    print(k,out[k])
json.dump(out,open(f'{R}/bench/v1_exact.json','w'),indent=1)
