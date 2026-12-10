#!/usr/bin/env python3
"""P2 + P4：query-ppl 分层里的 C−B 配对 CI；length×ppl 格的配体类构成与类内 ΔC。"""
import json
import numpy as np
from collections import Counter

R='/ssdcache/kimi-local/dev/ps2_runs/ps2_surpass_20261104/pocket_search'
meta=json.load(open(f'{R}/data10k_geo2/pockets_meta.json'))['meta']
ppl=json.load(open(f'{R}/bench/esm_ppl_chains.json'))
case=np.array([m['case'] for m in meta]); cls=np.array([m.get('cls','NA') for m in meta])
key2idx={(m['case'],int(m['site'])):i for i,m in enumerate(meta)}
def load(f):
    d=np.load(f,allow_pickle=True)
    idx=np.array([key2idx[(c,int(s))] for c,s in zip(d['case'],d['site'])])
    return d,idx
v5,i5=load(f'{R}/domain_split/split_v5_graded_split_perq.npz')
v6,i6=load(f'{R}/domain_split/split_v6_bv6_graded_split_perq.npz')
p6={int(i):k for k,i in enumerate(i6)}
keep=[k for k,i in enumerate(i5) if int(i) in p6]
j5=np.array(keep); j6=np.array([p6[int(i5[k])] for k in keep]); q=i5[j5]
cases=v5['case'][j5]
def ppl_of(i):
    vs=[ppl[f"{meta[i]['case']}_{c}"][0] for c in (meta[i].get('chains') or []) if f"{meta[i]['case']}_{c}" in ppl]
    return float(np.mean(vs)) if vs else np.nan
def len_of(i):
    vs=[ppl[f"{meta[i]['case']}_{c}"][1] for c in (meta[i].get('chains') or []) if f"{meta[i]['case']}_{c}" in ppl]
    return float(np.mean(vs)) if vs else np.nan
P=np.array([ppl_of(i) for i in q]); L=np.array([len_of(i) for i in q])
Cg=v5['C_exactR1'][j5]; Bg=v5['B_exactR1'][j5]; gap=Cg-Bg
dC=v6['C_exactR1'][j6]-v5['C_exactR1'][j5]
ok=np.isfinite(P)&np.isfinite(gap)&np.isfinite(dC)
def boot(d,cs,nb=2000,seed=0):
    okm=np.isfinite(d); d=d[okm]; cs=cs[okm]
    u=np.unique(cs); sums=np.array([np.nansum(d[cs==c]) for c in u])
    cnts=np.array([np.isfinite(d[cs==c]).sum() for c in u],float)
    rng=np.random.default_rng(seed); pick=rng.integers(0,len(u),size=(nb,len(u)))
    bs=sums[pick].sum(1)/np.maximum(cnts[pick].sum(1),1)
    return (float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5)))
qs=np.nanquantile(P[ok],[.25,.5,.75])
bins={'Q1 most familiar':P<=qs[0],'Q2':(P>qs[0])&(P<=qs[1]),'Q3':(P>qs[1])&(P<=qs[2]),'Q4 least familiar':P>qs[2]}
print('== P2: C-B gap by query-ppl quartile')
out={'gap_ci':{}}
for k,sel in bins.items():
    s=sel&ok
    lo,hi=boot(gap[s],cases[s])
    out['gap_ci'][k]={'n':int(s.sum()),'gap':float(np.mean(gap[s])),'ci':[lo,hi]}
    print(f"  {k}: n={int(s.sum())} gap={np.mean(gap[s]):+.3f} [{lo:+.3f},{hi:+.3f}]")
# P4
lq=np.nanquantile(L[ok],[1/3,2/3])
print('== P4: length x ppl cells (class composition + within-class dC)')
out['cells']={}
for lab,msk in (('short',L<=lq[0]),('mid',(L>lq[0])&(L<=lq[1])),('long',L>lq[1])):
    for plab,pmsk in (('low-ppl',P<=np.nanmedian(P[ok])),('high-ppl',P>np.nanmedian(P[ok]))):
        s=msk&pmsk&ok
        if s.sum()<30: continue
        cc=Counter(cls[q[s]])
        by={}
        for c in set(cls[q[s]]):
            m2=s&(cls[q]==c)
            if m2.sum()>=10: by[c]={'n':int(m2.sum()),'dC':float(np.nanmean(dC[m2]))}
        out['cells'][f'{lab}|{plab}']={'n':int(s.sum()),'dC':float(np.nanmean(dC[s])),
                                       'classes':dict(cc),'by_class':by}
        print(f"  {lab}|{plab}: n={int(s.sum())} dC={np.nanmean(dC[s]):+.3f} cls={dict(cc)} by={ {k:round(v['dC'],3) for k,v in by.items()} }")
# Q1 - Q4 的差值 CI（独立重采样）
import numpy as np
def boot_mean(x,cs,nb=3000,seed=0):
    ok=np.isfinite(x); x=x[ok]; cs=cs[ok]
    u,inv=np.unique(cs,return_inverse=True)
    sums=np.bincount(inv,weights=x,minlength=len(u)); cnts=np.bincount(inv,minlength=len(u)).astype(float)
    rng=np.random.default_rng(seed); pick=rng.integers(0,len(u),size=(nb,len(u)))
    return sums[pick].sum(1)/np.maximum(cnts[pick].sum(1),1)
b1=boot_mean(gap[bins['Q1 most familiar']],cases[bins['Q1 most familiar']])
b4=boot_mean(gap[bins['Q4 least familiar']],cases[bins['Q4 least familiar']])
d=b1-b4
out['gap_diff_Q1_Q4']={'mean':float(d.mean()),'ci':[float(np.percentile(d,2.5)),float(np.percentile(d,97.5))]}
print('Q1-Q4 gap diff', round(float(d.mean()),3), [round(float(np.percentile(d,2.5)),3),round(float(np.percentile(d,97.5)),3)])
# 类重加权（direct standardization 到全局类分布）
glob=Counter(cls[q[ok]]); tot=sum(glob.values()); w={k:v/tot for k,v in glob.items()}
for cell,r in out['cells'].items():
    std=0.0; cov=0.0
    for c,ww in w.items():
        if c in r['by_class']: std+=ww*r['by_class'][c]['dC']; cov+=ww
        elif c in r['classes']:
            pass
    r['dC_std']=float(std/cov) if cov>0 else None
    r['class_coverage']=float(cov)
print('standardized:', {k:(round(v['dC'],3), None if v['dC_std'] is None else round(v['dC_std'],3), round(v['class_coverage'],2)) for k,v in out['cells'].items()})
json.dump(out,open(f'{R}/bench/p1c_ci_class.json','w'),indent=1)
