#!/usr/bin/env python3
"""目标侧 ppl：对每个 query 的 v5 top-1 目标口袋的链补算 ppl。"""
import json, os, sys
from collections import defaultdict
import numpy as np
R='/ssdcache/kimi-local/dev/ps2_runs/ps2_surpass_20261104/pocket_search'
DS='/ssdcache/kimi-local/dev/work/ps2_dataset_v2_polymer/train'
AA3={'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G','HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S','THR':'T','TRP':'W','TYR':'Y','VAL':'V','MSE':'M','SEC':'U','PYL':'O'}
os.environ.setdefault('CUDA_VISIBLE_DEVICES','1')
meta=json.load(open(f'{R}/data10k_geo2/pockets_meta.json'))['meta']
split=json.load(open(f'{R}/domain_split/split_v5.json'))
v6=json.load(open(f'{R}/domain_split/split_v6.json'))
from collections import Counter
ccd=np.array([m['ccd'] or 'NA' for m in meta]); case=np.array([m['case'] for m in meta])
grp=np.array([split[m['case']] for m in meta]); db=np.where(grp!='test')[0]
cnt=Counter(ccd[db]); q=np.array([i for i in np.where(grp=='test')[0] if cnt.get(ccd[i],0)>=2])
ex={c for c,g in v6.items() if g=='excluded'}; exc=np.array([case[j] in ex for j in db])
d=np.load(f'{R}/runs_c_v2/esm_emb.npz'); C=np.zeros((len(meta),d['emb'].shape[1]),np.float32); C[d['idx']]=d['emb']
cok=np.linalg.norm(C,axis=1)>1e-8; C=C/np.maximum(np.linalg.norm(C,axis=1,keepdims=True),1e-8)
S=C[q]@C[db].T; S[:,~cok[db]]=-np.inf
top=np.array([int(np.argmax(S[i])) for i in range(len(q))]); tgt=db[top]
print('queries',len(q),'targets',len(set(tgt.tolist())),flush=True)
ppl=json.load(open(f'{R}/bench/esm_ppl_chains.json'))
need_cases=sorted({str(case[t]) for t in tgt})
seqs={}
for cs in need_cases:
    try: rows=open(f'{DS}/{cs}.residue_map.csv').read().splitlines()[1:]
    except FileNotFoundError: continue
    ch=defaultdict(list)
    for row in rows:
        f=row.split(',')
        if len(f)<4: continue
        ch[f[0]].append(AA3.get(f[3].strip(),'X'))
    seqs[cs]={k:''.join(v)[:512] for k,v in ch.items() if v}
need=[]
for t in set(tgt.tolist()):
    cs=str(case[t])
    for c in (meta[t].get('chains') or []):
        nm=f'{cs}_{c}'
        if nm in ppl or c not in seqs.get(cs, {}): continue
        if len(seqs[cs][c])>=20: need.append((nm,seqs[cs][c]))
need=list({x[0]:x for x in need}.values()); print('need',len(need),flush=True)
import torch, esm
dev=torch.device('cuda'); model,alphabet=esm.pretrained.esm2_t33_650M_UR50D(); model=model.to(dev).eval()
bc=alphabet.get_batch_converter(); mi=alphabet.mask_idx
aidx={aa:alphabet.get_idx(aa) for aa in 'ACDEFGHIKLMNPQRSTVWYX'}
need.sort(key=lambda x:len(x[1])); K=12; B=16
with torch.inference_mode():
    for st in range(0,len(need),B):
        grp_=need[st:st+B]; _,_,toks=bc(grp_); toks=toks.to(dev)
        mn=min(len(s) for _,s in grp_); K2=min(K,mn); pos=np.unique(np.linspace(0,mn-1,K2).round().astype(int))
        tot=np.zeros(len(grp_)); cn=np.zeros(len(grp_))
        for j in pos:
            t2=toks.clone(); t2[:,j+1]=mi
            lg=model(t2,repr_layers=[],return_contacts=False)['logits'][:,j+1]
            lp=torch.log_softmax(lg.float(),-1)
            tg=torch.tensor([aidx.get(s[j],aidx['X']) for _,s in grp_],device=dev)
            tot+=lp.gather(1,tg[:,None]).squeeze(1).cpu().numpy(); cn+=1
        for (nm,s),tt,nn in zip(grp_,tot,cn): ppl[nm]=[float(tt/max(nn,1)),len(s)]
        if st%(B*20)==0: print(f'  {st}/{len(need)}',flush=True)
json.dump(ppl,open(f'{R}/bench/esm_ppl_chains_plus_targets.json','w'))
print('done total',len(ppl),flush=True)
