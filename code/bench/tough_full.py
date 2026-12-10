#!/usr/bin/env python3
"""Full TOUGH-M1 AUC (all official pairs) from precomputed pocket embeddings."""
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
def sc(k,i,j):
    if k=='A': return float(A[i]@A[j])
    if k=='B': return float(B[idxB[names[i]]]@B[idxB[names[j]]]) if names[i] in idxB and names[j] in idxB else np.nan
    if k=='C': return float(C[idxC[names[i]]]@C[idxC[names[j]]]) if names[i] in idxC and names[j] in idxC else np.nan
    if k=='comp': return float(comp[i]@comp[j])
    if k=='natom': return min(natom[i],natom[j])/max(natom[i],natom[j])
def load(path,lab):
    out=[]
    for ln in open(path):
        f=ln.split()
        if len(f)<2: continue
        q,t=f[0],f[1]
        if q in pos and t in pos: out.append((pos[q],pos[t],lab))
    return out
def load_unique(path,lab):
    out=[]; seen=set()
    for ln in open(path):
        f=ln.split()
        if len(f)<2: continue
        q,t=f[0],f[1]
        if (q,t) in seen: continue
        seen.add((q,t))
        if q in pos and t in pos: out.append((pos[q],pos[t],lab))
    return out
P=load_unique('tough/TOUGH-M1_positive.list',1)+load_unique('tough/TOUGH-M1_negative.list',0)
print('pairs',len(P))
lab=np.array([x[2] for x in P]); qi=np.array([x[0] for x in P]); ti=np.array([x[1] for x in P])
def auc(y,s):
    m=np.isfinite(s); y=y[m]; s=s[m]
    from scipy.stats import rankdata
    r=rankdata(s); p=y.sum(); n=len(y)-p
    return float((r[y==1].sum()-p*(p+1)/2)/(p*n))
out={}
for k in ('A','B','C','comp','natom'):
    s=np.array([sc(k,i,j) for i,j in zip(qi,ti)])
    out[k]=dict(auc=round(auc(lab,s),4),n=int(np.isfinite(s).sum()))
    print(k,out[k],flush=True)
def counts(path):
    n=0; u=set()
    for ln in open(path):
        f=ln.split()
        if len(f)<2: continue
        n+=1; u.add((f[0],f[1]))
    return n,len(u)
pn,pu=counts('tough/TOUGH-M1_positive.list'); nn,nu=counts('tough/TOUGH-M1_negative.list')
out['dedupe']=dict(pos_lines=pn,pos_unique=pu,neg_lines=nn,neg_unique=nu,pairs_scored=len(P),
                   duplicates_removed=(pn+nn)-(pu+nu),pairs_missing=(pu+nu)-len(P))
json.dump(out,open('tough_full_auc.json','w'),indent=1)
# PDB ID overlap with B training cases
meta=json.load(open('data10k_geo2/pockets_meta.json'))['meta']
split=json.load(open('domain_split/split_v5.json'))
tr={m['case'] for m in meta if split.get(m['case']) in ('train','val')}
tough_ids={n[:4] for n in names}
print('TOUGH PDB ids',len(tough_ids),'B-train cases',len(tr),'overlap',len(tough_ids&tr))
json.dump({'tough_ids':len(tough_ids),'train_cases':len(tr),'overlap':len(tough_ids&tr),'pairs':len(P)},
          open('tough_overlap.json','w'),indent=1)
