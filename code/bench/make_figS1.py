#!/usr/bin/env python3
"""Figure S1: membership-level test (C v5 vs v6, members vs non-members).

Panel (a): grouped bars with case-level cluster-bootstrap 95% CIs for each mean.
Panel (b): forest plot of DeltaC with 95% CI (members minus non-members annotated).

Outputs: manuscript/figs/figS1_membership.{pdf,png,svg}
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = '/ssdcache/kimi-local/dev/ps2_runs/ps2_surpass_20261104/pocket_search'
OUT = '/ssdcache/kimi-local/dev/ps2_runs/ps2_surpass_20261104/pocket_retrieval_repo/manuscript/figs'

meta = json.load(open(f'{R}/data10k_geo2/pockets_meta.json'))['meta']
mem = json.load(open(f'{R}/bench/esm_membership.json'))
key2idx = {(m['case'], int(m['site'])): i for i, m in enumerate(meta)}
v5 = np.load(f'{R}/domain_split/split_v5_graded_split_perq.npz', allow_pickle=True)
v6 = np.load(f'{R}/domain_split/split_v6_bv6_graded_split_perq.npz', allow_pickle=True)
k5 = [f'{c}|{s}' for c, s in zip(v5['case'], v5['site'])]
k6 = [f'{c}|{s}' for c, s in zip(v6['case'], v6['site'])]
p6 = {k: i for i, k in enumerate(k6)}
keep = np.array([i for i, k in enumerate(k5) if k in p6])
j5 = keep
j6 = np.array([p6[k5[i]] for i in keep])
q = np.array([key2idx[(v5['case'][i], int(v5['site'][i]))] for i in j5])
cases = v5['case'][j5]


def grp(i, key):
    vs = [mem[f"{meta[i]['case']}_{c}"][key] for c in (meta[i].get('chains') or [])
          if f"{meta[i]['case']}_{c}" in mem]
    return any(vs) if vs else None


def boot_mean(d, cs, nb=2000, seed=0):
    ok = np.isfinite(d); d = d[ok]; cs = cs[ok]
    u = np.unique(cs)
    sums = np.array([np.nansum(d[cs == c]) for c in u])
    cnt = np.array([np.isfinite(d[cs == c]).sum() for c in u], float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(u), size=(nb, len(u)))
    return sums[pick].sum(1) / np.maximum(cnt[pick].sum(1), 1)


groups = [('strict\nmembers', 'strict', True), ('strict\nnon-members', 'strict', False),
          ('loose\nmembers', 'loose', True), ('loose\nnon-members', 'loose', False)]
rows = []
for label, key, want in groups:
    M = np.array([grp(i, key) for i in q], dtype=object)
    sel = M == want
    r5 = v5['C_exactR1'][j5][sel]
    r6 = v6['C_exactR1'][j6][sel]
    cs = cases[sel]
    b5 = boot_mean(r5, cs); b6 = boot_mean(r6, cs)
    rows.append(dict(label=label, n=int(sel.sum()), v5=float(np.nanmean(r5)), v6=float(np.nanmean(r6)),
                     v5_ci=(float(np.percentile(b5, 2.5)), float(np.percentile(b5, 97.5))),
                     v6_ci=(float(np.percentile(b6, 2.5)), float(np.percentile(b6, 97.5))),
                     d=float(np.nanmean(r6) - np.nanmean(r5)), d_ci=(0, 0)))
    # Delta CI: paired
    d = r6 - r5
    bd = boot_mean(d, cs)
    rows[-1]['d_ci'] = (float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5)))

os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.8, 'pdf.fonttype': 42})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={'width_ratios': [1.25, 1]})

x = np.arange(len(rows))
w = 0.36
v5v = [r['v5'] for r in rows]; v6v = [r['v6'] for r in rows]
e5 = [[r['v5'] - r['v5_ci'][0] for r in rows], [r['v5_ci'][1] - r['v5'] for r in rows]]
e6 = [[r['v6'] - r['v6_ci'][0] for r in rows], [r['v6_ci'][1] - r['v6'] for r in rows]]
ax1.bar(x - w / 2, v5v, w, yerr=e5, capsize=2.5, color='#4C72B0', ecolor='#222222',
        error_kw={'lw': 0.8}, label='v5 (no control)')
ax1.bar(x + w / 2, v6v, w, yerr=e6, capsize=2.5, color='#DD8452', ecolor='#222222',
        error_kw={'lw': 0.8}, label='v6 (structure–ligand control)')
for i, r in enumerate(rows):
    ax1.text(i, max(r['v5_ci'][1], r['v6_ci'][1]) + 0.012, f"n={r['n']}", ha='center', va='bottom', fontsize=7)
ax1.set_xticks(x); ax1.set_xticklabels([r['label'] for r in rows], fontsize=7)
ax1.set_ylabel('C, R@1'); ax1.set_ylim(0, 0.42)
ax1.legend(frameon=False, fontsize=7, loc='upper right')
ax1.set_title('a  sequence encoder, by pretraining membership', fontsize=8, loc='left')

y = np.arange(len(rows))[::-1]
d = [r['d'] for r in rows]
lo = [r['d'] - r['d_ci'][0] for r in rows]
hi = [r['d_ci'][1] - r['d'] for r in rows]
ax2.errorbar(d, y, xerr=[lo, hi], fmt='o', ms=4, color='#222222', ecolor='#777777',
             elinewidth=1, capsize=2.5)
ax2.axvline(0, color='#999999', lw=0.8, ls=':')
for yy, r in zip(y, rows):
    ax2.text(r['d'], yy + 0.20, f"{r['d']:+.3f}", ha='center', va='bottom', fontsize=7)
ax2.set_yticks(y); ax2.set_yticklabels([r['label'].replace('\n', ' ') for r in rows], fontsize=7)
ax2.set_xlabel(r'$\Delta$R@1 (v6 $-$ v5)')
ax2.set_xlim(-0.45, 0.10); ax2.set_ylim(-0.6, 3.55)
ax2.set_title('b  collapse by group', fontsize=8, loc='left')

fig.tight_layout()
for ext in ('pdf', 'png', 'svg'):
    fig.savefig(f'{OUT}/figS1_membership.{ext}', dpi=300)
print('wrote', OUT, [r['d'] for r in rows])
