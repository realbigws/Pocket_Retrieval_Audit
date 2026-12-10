#!/usr/bin/env python3
"""Verify the Supplementary Data package: md5 + size from SD13, key shape checks."""
import csv, gzip, hashlib, json, os, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'supplementary_data')
SD13 = os.path.join(ROOT, 'SD13_checksums.tsv')
fail = 0

def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()

rows = list(csv.reader(open(SD13), delimiter='\t'))[1:]
for rel, size, digest in rows:
    p = os.path.join(ROOT, rel)
    if not os.path.exists(p):
        print(f'[FAIL] missing {rel}'); fail = 1; continue
    if os.path.getsize(p) != int(size):
        print(f'[FAIL] size {rel}: {os.path.getsize(p)} != {size}'); fail = 1; continue
    if md5(p) != digest:
        print(f'[FAIL] md5 {rel}'); fail = 1
print(f'[ok]   {len(rows)} files match SD13' if not fail else '[FAIL] checksum mismatches')

# shape checks
def check(cond, msg):
    global fail
    print(('[ok]   ' if cond else '[FAIL] ') + msg)
    fail = fail or (not cond)

sd2 = list(csv.reader(open(os.path.join(ROOT, 'SD2_per_query_metrics.csv'))))
check(len(sd2) == 1264, f'SD2 rows = {len(sd2)-1} (want 1263)')
check(len(sd2[0]) == 24, f'SD2 columns = {len(sd2[0])} (want 24)')

sd8 = list(csv.reader(open(os.path.join(ROOT, 'SD8_stats_tests.csv'))))
check(len(sd8) == 91, f'SD8 tests = {len(sd8)-1} (want 90)')

sd6 = os.path.join(ROOT, 'SD6_significance_11934.tsv.gz')
with gzip.open(sd6, 'rt') as f:
    n6 = sum(1 for _ in f)
check(abs(n6 - 52991) <= 1, f'SD6 lines = {n6} (want 52991)')

sd7 = list(csv.reader(open(os.path.join(ROOT, 'SD7_esm_ppl_chains.tsv')), delimiter='\t'))
check(len(sd7) == 4174, f'SD7 chains = {len(sd7)-1} (want 4173)')

sys.exit(fail)
