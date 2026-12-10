#!/usr/bin/env python3
"""R4/R5/R6: n 表、配体类宏平均、正例数分布。"""
import json,numpy as np
from collections import Counter,defaultdict
R='/ssdcache/kimi-local/dev/ps2_runs/ps2_surpass_20261104/pocket_search'
meta=json.load(open(f'{R}/data10k_geo2/pockets_meta.json'))['meta']
key2idx={(m['case'],int(m['site'])):i for i,m in enumerate(meta)}
cls={i:(m.get('cls') or 'NA') for i,m in enumerate(meta)}
files={'v5':f'{R}/domain_split/split_v5_graded_split_perq.npz',
       'mask0.7':f'{R}/sig/perq/v5_split_mask0.7_perq.npz',
       'mask0.5':f'{R}/sig/perq/v5_split_mask0.5_perq.npz',
       'v6':f'{R}/domain_split/split_v6_bv6_graded_split_perq.npz'}
data={}
for k,f in files.items():
    d=np.load(f,allow_pickle=True); idx=np.array([key2idx[(c,int(s))] for c,s in zip(d['case'],d['site'])])
    data[k]=(d,idx)
def row(d,idx,m):
    k1=f'{m}_exactR1' if f'{m}_exactR1' in d else f'{m}_R1'
    k2=f'{m}_exactAUC' if f'{m}_exactAUC' in d else f'{m}_AUC'
    r1=d[k1]; au=d[k2]
    ok=np.isfinite(r1)
    return r1,au,ok
out={'n_table':[],'macro':[],'positives':{}}
for setting,(d,idx) in data.items():
    for m in ('A','B','C','AB','BC'):
        r1,au,ok=row(d,idx,m)
        out['n_table'].append(dict(setting=setting,method=m,countable=len(r1),valid=int(ok.sum()),
                                   clusters=len(set(d['case'][ok]))))
# macro over classes n>=20
for setting,(d,idx) in data.items():
    for m in ('A','B','C','AB','BC'):
        r1,au,ok=row(d,idx,m)
        by=defaultdict(list)
        for i,o in enumerate(ok):
            if o: by[cls[int(idx[i])]].append(i)
        keep=[k for k,v in by.items() if len(v)>=20]
        macro_r1=float(np.mean([np.nanmean(r1[by[k]]) for k in keep]))
        macro_au=float(np.mean([np.nanmean(au[by[k]]) for k in keep]))
        out['macro'].append(dict(setting=setting,method=m,classes=len(keep),macro_R1=round(macro_r1,4),macro_AUC=round(macro_au,4)))
# positive count distribution (v5 library)
from collections import Counter as C
ccd=np.array([m['ccd'] or 'NA' for m in meta]); case=np.array([m['case'] for m in meta])
split=json.load(open(f'{R}/domain_split/split_v5.json'))
grp=np.array([split[m['case']] for m in meta]); db=np.where(grp!='test')[0]
cnt=C(ccd[db]); q=[i for i in np.where(grp=='test')[0] if cnt.get(ccd[i],0)>=2]
pos=np.array([sum(1 for j in db if ccd[j]==ccd[i]) for i in q])
out['positives']={'n':len(pos),'median':int(np.median(pos)),'p10':int(np.percentile(pos,10)),
                  'p90':int(np.percentile(pos,90)),'max':int(pos.max()),
                  'frac_one':float((pos==1).mean()),'frac_2_5':float(((pos>=2)&(pos<=5)).mean())}
json.dump(out,open(f'{R}/bench/r4_r5_tables.json','w'),indent=1)
print(json.dumps(out['positives'],indent=0))
print('n rows',len(out['n_table']),'macro rows',len(out['macro']))
for r in out['macro']:
    if r['method'] in ('B','C') and r['setting'] in ('v5','v6'): print(r)
