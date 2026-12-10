#!/usr/bin/env python3
"""Supervised C: MLP head on frozen ESM embeddings with the same SupCon objective as B.

Tests whether the 3D-vs-sequence reversal is a modality effect or a supervision effect.
"""
import json
import os,sys,numpy as np
from collections import Counter
import torch, torch.nn as nn, torch.nn.functional as F
R='.'
meta=json.load(open(f'{R}/data10k_geo2/pockets_meta.json'))['meta']
ccd=np.array([m['ccd'] or 'NA' for m in meta]); case=np.array([m['case'] for m in meta])
ccd_code=np.unique(ccd,return_inverse=True)[1]; case_code=np.unique(case,return_inverse=True)[1]
d=np.load(f'{R}/runs_c_v2/esm_emb.npz'); X=np.zeros((len(meta),d['emb'].shape[1]),np.float32); X[d['idx']]=d['emb']
X=X/np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-8)
dev='cuda'
class Head(nn.Module):
    def __init__(self,dim):
        super().__init__(); self.net=nn.Sequential(nn.Linear(dim,256),nn.ReLU(),nn.Linear(256,128))
    def forward(self,x): return F.normalize(self.net(x),dim=-1)
def train(split_path,seed=17,epochs=80):
    split=json.load(open(split_path))
    grp=np.array([split[m['case']] for m in meta])
    tr=np.where(np.isin(grp,['train','val']))[0]
    torch.manual_seed(seed); np.random.seed(seed)
    head=Head(X.shape[1]).to(dev); opt=torch.optim.Adam(head.parameters(),lr=1e-3)
    Xt=torch.tensor(X,device=dev)
    for ep in range(epochs):
        perm=np.random.permutation(tr); tot=0; nb=0
        for s in range(0,len(perm),256):
            idx=perm[s:s+256]
            if len(idx)<8: continue
            z=head(Xt[idx])
            c=torch.tensor(ccd_code[idx],device=dev); cs=torch.tensor(case_code[idx],device=dev)
            logits=(z@z.T)/0.1
            same=(c[:,None]==c[None,:]) & (cs[:,None]!=cs[None,:])
            self_mask=torch.eye(len(idx),dtype=torch.bool,device=dev)
            logits=logits.masked_fill(self_mask,-1e9)
            logp=logits-torch.logsumexp(logits,dim=1,keepdim=True)
            pos=same.float(); denom=pos.sum(1).clamp(min=1)
            loss=-(logp*pos).sum(1)/denom
            keep=(pos.sum(1)>0)
            if keep.any():
                loss=loss[keep].mean(); opt.zero_grad(); loss.backward(); opt.step(); tot+=float(loss); nb+=1
        if ep%20==0: print(' ep',ep,'loss',round(tot/max(nb,1),3),flush=True)
    return head
def evaluate(head,split_path):
    split=json.load(open(split_path)); grp=np.array([split[m['case']] for m in meta])
    db=np.where(np.isin(grp,['train','val']))[0]
    cnt=Counter(ccd[j] for j in db); q=np.array([i for i in np.where(grp=='test')[0] if cnt[ccd[i]]>=2])
    with torch.no_grad():
        Z=head(torch.tensor(X,device=dev)).cpu().numpy()
    S=Z[q]@Z[db].T; top=np.argmax(S,1)
    correct=(ccd[q]==ccd[db[top]])
    rel=(ccd[q][:,None]==ccd[db][None,:])
    aucs=[]
    for i in range(len(q)):
        o=np.argsort(-S[i]); r=rel[i][o]
        npos=int(r.sum()); nneg=len(r)-npos
        if npos and nneg:
            desc=np.where(r)[0]+1; asc=len(r)-desc+1
            aucs.append((asc.sum()-npos*(npos+1)/2)/(npos*nneg))
    v6=json.load(open(f'{R}/domain_split/split_v6.json')); ex={c for c,g in v6.items() if g=='excluded'}
    case_level=np.mean([case[db[top[i]]] in ex for i in np.where(correct)[0]]) if correct.any() else float('nan')
    return dict(n=int(len(q)),R1=round(float(correct.mean()),4),AUC=round(float(np.mean(aucs)),4),
                n_correct=int(correct.sum()),case_level=round(float(case_level),3))
out={}
for split in ('domain_split/split_v5.json','domain_split/split_v6.json'):
    for seed in (17,23,29):
        print('training on',split,'seed',seed,flush=True)
        h=train(split,seed=seed)
        out[f'{split}|{seed}']=evaluate(h,split)
        print(out[f'{split}|{seed}'],flush=True)
json.dump(out,open(f'{R}/bench/supervised_c.json','w'),indent=1)
