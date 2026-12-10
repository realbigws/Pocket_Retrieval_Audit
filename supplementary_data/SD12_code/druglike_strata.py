#!/usr/bin/env python3
"""Subset analysis: druglike-only vs other ligand classes."""
import json
import os,numpy as np
from collections import Counter,defaultdict
meta=json.load(open('data10k_geo2/pockets_meta.json'))['meta']
cls=np.array([m.get('cls') or 'NA' for m in meta])
key2idx={(m['case'],int(m['site'])):i for i,m in enumerate(meta)}
v5=np.load('domain_split/split_v5_graded_split_perq.npz',allow_pickle=True)
v6=np.load('domain_split/split_v6_bv6_graded_split_perq.npz',allow_pickle=True)
k5=[f'{c}|{s}' for c,s in zip(v5['case'],v5['site'])]; k6=[f'{c}|{s}' for c,s in zip(v6['case'],v6['site'])]
p6={k:i for i,k in enumerate(k6)}; keep=[i for i,k in enumerate(k5) if k in p6]
i5=np.array([key2idx[(v5['case'][i],int(v5['site'][i]))] for i in keep]); j6=np.array([p6[k5[i]] for i in keep])
print('class composition of countable queries:',Counter(cls[i5]))
for lab,sel in (('all',np.ones(len(i5),bool)),('druglike',cls[i5]=='druglike'),('non-druglike',cls[i5]!='druglike')):
    print('==',lab,'n',int(sel.sum()))
    for m in ('A','B','C'):
        r5=v5[f'{m}_exactR1'][np.array(keep)][sel]; r6=v6[f'{m}_exactR1'][j6][sel]
        print(f'  {m}: v5={np.nanmean(r5):.3f} v6={np.nanmean(r6):.3f} d={np.nanmean(r6)-np.nanmean(r5):+.3f}')
