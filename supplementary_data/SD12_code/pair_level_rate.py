#!/usr/bin/env python3
"""Pair-level conditional rate: among correct top-1, fraction whose target is a near-duplicate OF THAT QUERY."""
import json
import os,sys,numpy as np
from collections import defaultdict,Counter
import torch
sys.path.insert(0,'.'); sys.path.insert(0,'domain_split')
import descriptor_eval as DE
from train_pointnet import PocketNet,collate
R='.'
meta=json.load(open(f'{R}/data10k_geo2/pockets_meta.json'))['meta']
v5=json.load(open(f'{R}/domain_split/split_v5.json')); v6=json.load(open(f'{R}/domain_split/split_v6.json'))
ccd=np.array([m['ccd'] or 'NA' for m in meta]); case=np.array([m['case'] for m in meta])
grp=np.array([v5[m['case']] for m in meta]); db=np.where(grp!='test')[0]
cnt=Counter(ccd[db]); q=np.array([i for i in np.where(grp=='test')[0] if cnt[ccd[i]]>=2])
tm=defaultdict(float)
for ln in open('tmp_chains_tm.m8'):
    f=ln.rstrip().split('\t')
    if len(f)<3: continue
    try: v=float(f[2])
    except: continue
    tm[(f[0],f[1])]=max(tm.get((f[0],f[1]),0.0),v)
def pair_tm(i,j):
    best=0.0
    for c1 in (meta[i].get('chains') or []):
        for c2 in (meta[j].get('chains') or []):
            k1,k2=f"{case[i]}_{c1}",f"{case[j]}_{c2}"
            best=max(best,tm.get((k1,k2),0.0),tm.get((k2,k1),0.0))
    return best
coords,feats,rid=DE.load_lists(f'{R}/data10k_geo2')
def embed(ckpt):
    m=PocketNet(in_dim=feats[0].shape[1]).cuda(); m.load_state_dict(torch.load(ckpt)); m.eval(); out=[]
    with torch.no_grad():
        for s in range(0,len(meta),256):
            idx=list(range(s,min(s+256,len(meta))))
            x,mm=collate([(coords[i],feats[i]) for i in idx]); out.append(m(x.cuda(),mm.cuda()).cpu().numpy())
    E=np.vstack(out); return E/np.maximum(np.linalg.norm(E,axis=1,keepdims=True),1e-8)
def rate(E,label):
    S=E[q]@E[db].T; top=np.argmax(S,axis=1)
    correct=np.array([ccd[q[i]]==ccd[db[top[i]]] for i in range(len(q))])
    cases=[]; r07=[]; r05=[]; cases_ex=[]
    ex={c for c,g in v6.items() if g=='excluded'}
    for i in np.where(correct)[0]:
        t=db[top[i]]; v=pair_tm(q[i],t)
        cases.append(case[q[i]]); r07.append(v>=0.7); r05.append(v>=0.5); cases_ex.append(case[t] in ex)
    cases=np.array(cases); r07=np.array(r07); r05=np.array(r05); ex_=np.array(cases_ex)
    def boot(x,nb=2000,seed=0):
        u=np.unique(cases); rng=np.random.default_rng(seed); bs=[]
        idx={c:np.where(cases==c)[0] for c in u}
        for _ in range(nb):
            pick=rng.choice(u,len(u)); vv=np.concatenate([x[idx[c]] for c in pick]); bs.append(vv.mean())
        return float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))
    def ci(x):
        u=np.unique(cases); rng=np.random.default_rng(0); bs=[]
        idx={c:np.where(cases==c)[0] for c in u}
        for _ in range(2000):
            pick=rng.choice(u,len(u)); vv=np.concatenate([x[idx[c]] for c in pick]); bs.append(vv.mean())
        return [round(float(np.percentile(bs,2.5)),3),round(float(np.percentile(bs,97.5)),3)]
    out=dict(method=label,n_correct=int(correct.sum()),
             pair_tm07=round(float(r07.mean()),3),ci07=ci(r07),
             pair_tm05=round(float(r05.mean()),3),ci05=ci(r05),
             case_level=round(float(ex_.mean()),3),ci_case=ci(ex_),
             target_chains=len({f"{case[db[top[i]]]}_{c}" for i in np.where(correct)[0] for c in (meta[db[top[i]]].get('chains') or [])}))
    print(label,out,flush=True); return out
res={}
for seed,ck in (('17',f'{R}/runs_b_geo2/pointnet.pt'),('23',f'{R}/runs_b_v5_s23/pointnet.pt'),('29',f'{R}/runs_b_v5_s29/pointnet.pt')):
    res[f'B_s{seed}']=rate(embed(ck),f'B_s{seed}')
d=np.load(f'{R}/runs_c_v2/esm_emb.npz'); C=np.zeros((len(meta),d['emb'].shape[1]),np.float32); C[d['idx']]=d['emb']
C=C/np.maximum(np.linalg.norm(C,axis=1,keepdims=True),1e-8)
res['C']=rate(C,'C')
json.dump(res,open(f'{R}/bench/pair_level_rate.json','w'),indent=1)
