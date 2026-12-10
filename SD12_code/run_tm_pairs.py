#!/usr/bin/env python3
"""TM-align over a fixed pair list (external structural aligner as an independent scorer).

pairs.tsv: <q_name>\t<t_name>\t<tag fields...>
out.tsv:   <tag fields...>\tTM\tNA
TM = TM-score normalized by the shorter structure.
"""
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
TM = os.path.join(HERE, 'TMalign')
POC = os.path.abspath(os.path.join(HERE, '..', 'fs', 'single'))


def run(pair):
    q, t, tag = pair
    try:
        out = subprocess.run([TM, f'{POC}/{q}.pdb', f'{POC}/{t}.pdb'],
                             capture_output=True, text=True, timeout=120).stdout
    except subprocess.TimeoutExpired:
        return tag + '\tNA'
    v1 = v2 = None
    for ln in out.splitlines():
        if ln.startswith('TM-score='):
            try:
                v = float(ln.split()[1])
            except (ValueError, IndexError):
                continue
            if v1 is None:
                v1 = v
            else:
                v2 = v
    if v1 is None:
        return tag + '\tNA'
    return tag + '\t' + f'{max(v1, v2 if v2 is not None else v1):.5f}'


def main():
    pairs = []
    for ln in open(sys.argv[1]):
        f = ln.rstrip('\n').split('\t')
        pairs.append((f[0].split('/')[-1][:-4], f[1].split('/')[-1][:-4], '\t'.join(f[2:])))
    njob = int(sys.argv[3]) if len(sys.argv) > 3 else 48
    with ProcessPoolExecutor(njob) as ex, open(sys.argv[2], 'w') as fo:
        for i, r in enumerate(ex.map(run, pairs, chunksize=64)):
            fo.write(r + '\n')
            if i % 5000 == 0:
                fo.flush()
                print(i, flush=True)


if __name__ == '__main__':
    main()
