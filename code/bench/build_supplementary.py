#!/usr/bin/env python3
"""Build the Supplementary Data package for the pocket-retrieval manuscript."""
import csv
import json
import os
import shutil
import subprocess
import numpy as np

DOCS = '/ssdcache/kimi-local/wangsheng-docs'
P = '/ssdcache/kimi-local/dev/ps2_runs/ps2_surpass_20261104/pocket_search'
# 权威副本 = 仓库内 supplementary_data（2026-12-10 事故：默认写 DOCS 导致发布副本落后仓库 17 个文件）
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.environ.get('SD_OUT', f'{REPO}/supplementary_data')
os.makedirs(OUT, exist_ok=True)

meta = json.load(open(f'{P}/data10k_geo2/pockets_meta.json'))['meta']
ccd = [m['ccd'] or 'NA' for m in meta]
cls = [m.get('cls', 'NA') for m in meta]
case = [m['case'] for m in meta]
key2idx = {(m['case'], int(m['site'])): i for i, m in enumerate(meta)}

# ---------- SD1 splits ----------
d1 = f'{OUT}/SD1_splits'
os.makedirs(d1, exist_ok=True)
for src, dst in [(f'{P}/domain_split/split_v5.json', 'split_v5.json'),
                 (f'{P}/domain_split/split_v6.json', 'split_v6.json'),
                 (f'{P}/splits/placebo_p1.json', 'placebo_p1.json'),
                 (f'{P}/domain_split/placebo_p1rank.json', 'placebo_p1rank.json')]:
    if os.path.exists(src):
        shutil.copy(src, f'{d1}/{dst}')

# ---------- SD2 per-query metrics ----------
def load(f):
    d = np.load(f, allow_pickle=True)
    idx = np.array([key2idx[(c, int(s))] for c, s in zip(d['case'], d['site'])])
    return d, idx

v5, i5 = load(f'{P}/domain_split/split_v5_graded_split_perq.npz')
v6, i6 = load(f'{P}/domain_split/split_v6_bv6_graded_split_perq.npz')
p6 = {int(i): k for k, i in enumerate(i6)}
rows = []
for k, i in enumerate(i5):
    if int(i) not in p6:
        continue
    j = p6[int(i)]
    r = dict(case=case[i], site=meta[i]['site'], ccd=ccd[i], cls=cls[i])
    for m in ('A', 'B', 'C', 'AB', 'BC'):
        r[f'{m}_R1_v5'] = v5[f'{m}_exactR1'][k]
        r[f'{m}_R1_v6'] = v6[f'{m}_exactR1'][j]
        r[f'{m}_AUC_v5'] = v5[f'{m}_exactAUC'][k]
        r[f'{m}_AUC_v6'] = v6[f'{m}_exactAUC'][j]
    rows.append(r)
with open(f'{OUT}/SD2_per_query_metrics.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print('SD2 rows', len(rows))

# ---------- SD3 benchmark cards ----------
d3 = f'{OUT}/SD3_benchmark_cards'
os.makedirs(d3, exist_ok=True)
for v in ('v5', 'v6', 'v3'):
    for ext in ('md', 'json'):
        s = f'{P}/BENCHMARK_CARD_{v}.{ext}'
        if os.path.exists(s):
            shutil.copy(s, f'{d3}/BENCHMARK_CARD_{v}.{ext}')

# ---------- SD4 masks footprint ----------
with open(f'{OUT}/SD4_masks_footprint.tsv', 'w') as f:
    f.write('mask\tscope\tremoved_pairs\tremoved_fraction\tremoved_positives\tpositive_fraction\taffected_queries\n')
    f.write('domain+chain\tv5\t5505\t0.000343\t623\t0.00280\t169/1273\n')
    f.write('domain+chain\tv6\t4755\t0.000315\t443\t0.00257\t159/1263\n')
    f.write('structural tau=0.7\tv5 (split)\t2307\t0.000144\t2307\t0.01038\t376/1273\n')
    f.write('structural tau=0.5\tv5 (split)\t5614\t0.000350\t5614\t0.02525\t631/1273\n')
    f.write('structural tau=0.7\tv5 (crossunit)\t2290\t0.000143\t2290\t1.0\t376/1268\n')
    f.write('structural tau=0.5\tv5 (crossunit)\t5581\t0.000350\t5581\t1.0\t631/1264\n')
    f.write('structural tau=0.7\tv6\t0\t0\t0\t0\t0\n')
    f.write('structural tau=0.5\tv6\t238\t0.000016\t238\t0.00138\t21/1263\n')

# ---------- SD5 placebo pairs ----------
if os.path.exists(f'{P}/splits/placebo_p1_pairs.csv'):
    shutil.copy(f'{P}/splits/placebo_p1_pairs.csv', f'{OUT}/SD5_placebo_p1_pairs.csv')

# ---------- SD6 significance (per-pair) ----------
src = f'{P}/sig/K4_NLIB_20261207.tsv'
if os.path.exists(src):
    subprocess.run(['gzip', '-c', src], stdout=open(f'{OUT}/SD6_significance_11934.tsv.gz', 'wb'), check=True)

# ---------- SD7 ppl ----------
ppl = json.load(open(f'{P}/bench/esm_ppl_chains_plus_targets.json'))
with open(f'{OUT}/SD7_esm_ppl_chains.tsv', 'w') as f:
    f.write('chain\tmean_logp\tlength\n')
    for k, v in sorted(ppl.items()):
        f.write(f'{k}\t{v[0]:.6f}\t{v[1]}\n')

# ---------- SD8 stats ----------
st = json.load(open(f'{P}/sig/stats_final_20261207.json'))
with open(f'{OUT}/SD8_stats_tests.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['scope', 'setting', 'method', 'metric', 'n', 'n_case', 'delta', 'ci_lo', 'ci_hi', 'p', 'q_bh'])
    for t in st['tests']:
        w.writerow([t['scope'], t['setting'], t['method'], t['metric'], t['n'], t['n_case'],
                    t['delta'], t['ci_lo'], t['ci_hi'], t['p'], t['q']])

# ---------- SD9 dual half ----------
dh = json.load(open(f'{P}/bench/dual_half_20261207.json'))
with open(f'{OUT}/SD9_dual_half.tsv', 'w') as f:
    f.write('half\tlibrary\tmethod\tR1\tAUC\tn\n')
    for h, d in dh['res'].items():
        for lib in ('v5', 'own', 'heldout'):
            if lib not in d:
                continue
            for m, (r1, auc, nn) in d[lib].items():
                f.write(f'{h}\t{lib}\t{m}\t{r1:.4f}\t{auc:.4f}\t{nn}\n')

# ---------- SD10 external scores ----------
for name in ('tmalign', 'pps'):
    src = f'{P}/pps/external_eval_{name}.json'
    if os.path.exists(src):
        shutil.copy(src, f'{OUT}/SD10_external_eval_{name}.json')

# ---------- SD11 conditional rates / transitions ----------
for name, src in (('conditional_rate', f'{P}/bench/conditional_rate.json'),
                  ('v1_exact', f'{P}/bench/v1_exact.json'),
                  ('s3_partial', f'{P}/bench/s3_partial_placebo.json')):
    if os.path.exists(src):
        shutil.copy(src, f'{OUT}/SD11_{name}.json')

# ---------- SD12 code ----------
d12 = f'{OUT}/SD12_code'
os.makedirs(d12, exist_ok=True)
files = [
    (f'{P}/bench/benchmark_card.py', 'benchmark_card.py'),
    (f'{P}/bench/make_v6.py', 'make_v6.py'),
    (f'{P}/bench/struct_audit.py', 'struct_audit.py'),
    (f'{P}/bench/stratify.py', 'stratify.py'),
    (f'{P}/bench/leak_dose.py', 'leak_dose.py'),
    (f'{P}/bench/eval_struct_mask_perq.py', 'eval_struct_mask.py'),
    (f'{P}/bench/conditional_rate.py', 'conditional_rate.py'),
    (f'{P}/bench/v1_exact.py', 'v1_exact.py'),
    (f'{P}/bench/s3_partial_placebo.py', 's3_partial_placebo.py'),
    (f'{P}/bench/dual_half.py', 'dual_half.py'),
    (f'{P}/bench/esm_ppl_audit.py', 'esm_ppl_audit.py'),
    (f'{P}/bench/p1c_closure.py', 'p1c_closure.py'),
    (f'{P}/bench/ppl_targets.py', 'ppl_targets.py'),
    (f'{P}/bench/esm_membership.py', 'esm_membership.py'),
    (f'{P}/sig/null_model.py', 'null_model.py'),
    (f'{P}/sig/stats_final.py', 'stats_final.py'),
    (f'{P}/domain_split/eval_graded.py', 'eval_graded.py'),
    (f'{P}/domain_split/eval_v3_cross.py', 'eval_v3_cross.py'),
    (f'{P}/tm/run_tm_pairs.py', 'run_tm_pairs.py'),
    (f'{P}/pps/external_eval.py', 'external_eval.py'),
]
for src, dst in files:
    if os.path.exists(src):
        shutil.copy(src, f'{d12}/{dst}')

# ---------- SD13 checksums ----------
with open(f'{OUT}/SD13_checksums.tsv', 'w') as f:
    f.write('file\tbytes\tmd5\n')
    for root, _, fs in os.walk(OUT):
        for fn in sorted(fs):
            if fn == 'SD13_checksums.tsv':
                continue
            p = os.path.join(root, fn)
            md5 = subprocess.run(['md5sum', p], capture_output=True, text=True).stdout.split()[0]
            rel = os.path.relpath(p, OUT)
            f.write(f'{rel}\t{os.path.getsize(p)}\t{md5}\n')

print('done', OUT)
