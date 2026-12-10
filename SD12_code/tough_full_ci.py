#!/usr/bin/env python3
"""Cluster bootstrap CI for the full TOUGH-M1 AUC (query-PDB and target-PDB clusters)."""
import numpy as np,json,sys
sys.path.insert(0,'.'); sys.path.insert(0,'domain_split')
import descriptor_eval as DE
from eval_v3_cross import l2n
z=np.load('tough_feats.npz',allow_pickle=True)
names=list(z['names']); coords=list(z['coords']); feats=list(z['feats']); rid=list(z['rid'])
pos={n:i for i,n in enumerate(names)}
A=l2n(np.vstack([DE.descriptor(coords[i],feats[i],rid[i]) for i in range(len(names))]))
Bz=np.load('tough_emb_b.npz',allow_pickle=True); Bn=list(Bz['names']); B=l2n(Bz['emb'])
Cz=np.load('tough_emb_c.npz',allow_pickle=True); Cn=list(Cz['names']); C=l2n(Cz['emb'])
comp=l2n(np.vstack([feats[i][:,:20].sum(0) for i in range(len(names))]).astype(np.float32))
natom=np.array([len(coords[i]) for i in range(len(names))],float)
idxB={n:i for i,n in enumerate(Bn)}; idxC={n:i for i,n in enumerate(Cn)}
def load(path,lab,seen=None):
    out=[]
    for ln in open(path):
        f=ln.split()
        if len(f)<2: continue
        q,t=f[0],f[1]
        if seen is not None:
            if (q,t) in seen: continue
            seen.add((q,t))
        if q in pos and t in pos: out.append((pos[q],pos[t],lab,q[:4],t[:4]))
    return out
seen=set()
P=load('tough/TOUGH-M1_positive.list',1,seen)+load('tough/TOUGH-M1_negative.list',0,seen)
lab=np.array([x[2] for x in P]); qi=np.array([x[0] for x in P]); ti=np.array([x[1] for x in P])
qid=np.array([x[3] for x in P]); tid=np.array([x[4] for x in P])
def auc(y,s):
    from scipy.stats import rankdata
    r=rankdata(s); p=y.sum(); n=len(y)-p
    return (r[y==1].sum()-p*(p+1)/2)/(p*n)
S={}
S['A']=np.array([float(A[i]@A[j]) for i,j in zip(qi,ti)])
S['B']=np.array([float(B[idxB[names[i]]]@B[idxB[names[j]]]) if names[i] in idxB and names[j] in idxB else np.nan for i,j in zip(qi,ti)])
S['C']=np.array([float(C[idxC[names[i]]]@C[idxC[names[j]]]) if names[i] in idxC and names[j] in idxC else np.nan for i,j in zip(qi,ti)])
S['comp']=np.array([float(comp[i]@comp[j]) for i,j in zip(qi,ti)])
S['natom']=np.array([min(natom[i],natom[j])/max(natom[i],natom[j]) for i,j in zip(qi,ti)])
out={}
rng=np.random.default_rng(0)
for cname,cl in (('query',qid),('target',tid)):
    u,codes=np.unique(cl,return_inverse=True)
    idxs=[np.where(codes==k)[0] for k in range(len(u))]
    for k,s in S.items():
        m=np.isfinite(s); y=lab[m]; ss=s[m]; cc=codes[m]
        idxs=[np.where(cc==j)[0] for j in range(len(u))]
        bs=[]
        for _ in range(200):
            pick=rng.integers(0,len(u),len(u))
            sel=np.concatenate([idxs[j] for j in pick])
            if y[sel].sum() in (0,len(sel)): continue
            bs.append(auc(y[sel],ss[sel]))
        out[f'{k}|{cname}']=dict(auc=round(float(auc(y,ss)),4),
                                 ci=[round(float(np.percentile(bs,2.5)),4),round(float(np.percentile(bs,97.5)),4)],
                                 n=int(m.sum()),clusters=int(len(u)))
        print(k,cname,out[f'{k}|{cname}'],flush=True)
json.dump(out,open('tough_full_ci.json','w'),indent=1)
