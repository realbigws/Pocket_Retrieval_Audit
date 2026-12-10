#!/usr/bin/env python3
"""P1c 补：目标侧成员率、正例数匹配的基线差、链账目。"""
import json
import os,numpy as np
from collections import Counter,defaultdict
from scipy.stats import fisher_exact
R='.'
meta=json.load(open(f'{R}/data10k_geo2/pockets_meta.json'))['meta']
v5=json.load(open(f'{R}/domain_split/split_v5.json')); v6=json.load(open(f'{R}/domain_split/split_v6.json'))
mem=json.load(open(f'{R}/bench/esm_membership.json'))
ccd=[m['ccd'] or 'NA' for m in meta]; case=[m['case'] for m in meta]
grp=np.array([v5[m['case']] for m in meta]); db=np.where(grp!='test')[0]
cnt=Counter(ccd[j] for j in db); q=[i for i in np.where(grp=='test')[0] if cnt[ccd[i]]>=2]
ex={c for c,g in v6.items() if g=='excluded'}
# 链账目
allch={f"{m['case']}_{c}" for m in meta for c in (m.get('chains') or [])}
fasta=set(l.strip()[1:] for l in open(f'{R}/refs/chains_c.fasta') if l.startswith('>'))
print('chains in meta',len(allch),'in fasta',len(fasta),'missing',len(allch-fasta))
# 目标侧：C 的 v5 top-1 中被 v6 删除的
d=np.load(f'{R}/runs_c_v2/esm_emb.npz'); C=np.zeros((len(meta),d['emb'].shape[1]),np.float32); C[d['idx']]=d['emb']
cok=np.linalg.norm(C,axis=1)>1e-8; C=C/np.maximum(np.linalg.norm(C,axis=1,keepdims=True),1e-8)
S=C[q]@C[db].T; S[:,~cok[db]]=-np.inf
top=np.array([int(np.argmax(S[i])) for i in range(len(q))]); tgt=db[top]
correct=(np.array(ccd)[q]==np.array(ccd)[tgt]); removed=correct & np.array([case[j] in ex for j in db[top]])
def chains_of(idx_list):
    s=set()
    for i in idx_list:
        for c in (meta[i].get('chains') or []): s.add(f"{case[i]}_{c}")
    return s
tgt_ch=chains_of(tgt[removed]); lib_ch={f"{case[j]}_{c}" for j in db for c in (meta[j].get('chains') or [])}
def rate(chs,key):
    v=[mem[k][key] for k in chs if k in mem]; return len(v), sum(v)/max(len(v),1)
out={}
for key in ('strict','loose'):
    n1,r1=rate(tgt_ch,key); n2,r2=rate(lib_ch,key)
    # Fisher: members vs non among tested chains
    a=round(r1*n1); c=round(r2*n2)
    tab=[[a,n1-a],[c,n2-c]]
    orr,p=fisher_exact(tab)
    out[key]=dict(target_n=n1,target_rate=r1,lib_n=n2,lib_rate=r2,odds=orr,p=float(p))
    print(key,'target',n1,round(r1,4),'lib',n2,round(r2,4),'OR',round(orr,3),'p',p)
# 正例数匹配
npos=np.array([sum(1 for j in db if ccd[j]==ccd[i]) for i in q])
def member(i,key):
    vs=[mem[f"{meta[i]['case']}_{c}"][key] for c in (meta[i].get('chains') or []) if f"{meta[i]['case']}_{c}" in mem]
    return any(vs) if vs else False
r1v=np.load(f'{R}/domain_split/split_v5_graded_split_perq.npz',allow_pickle=True)
k5=[f'{c}|{s}' for c,s in zip(r1v['case'],r1v['site'])]; key2idx={(m['case'],int(m['site'])):i for i,m in enumerate(meta)}
pos={int(i):k for k,i in enumerate(q)}
cuv={}
for k,kk in zip(k5,r1v['C_exactR1']):
    i=key2idx[(k.split('|')[0],int(k.split('|')[1]))]; 
    if int(i) in pos: cuv[int(i)]=kk
bins=[(2,5),(6,20),(21,100),(101,10**9)]
rows=[]; qa=np.array(q)
for key in ('strict','loose'):
    mm=np.array([member(i,key) for i in q])
    for lo,hi in bins:
        sel=np.array([(lo<=np_<=hi) and (i in cuv) and np.isfinite(cuv[i]) for i,np_ in zip(q,npos)])
        if sel.sum()<20: continue
        m=sel&mm; nm=sel&~mm
        if m.sum()<10 or nm.sum()<10: continue
        r_m=float(np.mean([cuv[int(i)] for i in qa[m]])); r_nm=float(np.mean([cuv[int(i)] for i in qa[nm]]))
        rows.append(dict(key=key,lo=lo,hi=hi,n_m=int(m.sum()),n_nm=int(nm.sum()),
                         R1_m=round(r_m,3),R1_nm=round(r_nm,3)))
        print(key,lo,hi,'n',int(m.sum()),int(nm.sum()),'R1',rows[-1]['R1_m'],rows[-1]['R1_nm'])
out['matched']=rows
out['chains']={'meta':len(allch),'fasta':len(fasta),'missing':len(allch-fasta)}
json.dump(out,open(f'{R}/bench/membership_target_side.json','w'),indent=1)
