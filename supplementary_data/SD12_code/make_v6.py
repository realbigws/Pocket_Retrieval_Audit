#!/usr/bin/env python3
"""v6：在 v5（序列两两切分）之上，再排除"结构+同配体"泄漏。

规则：若某 test 口袋与某非 test 口袋满足
  (a) 链级 Foldseek TM ≥ 0.7，且
  (b) 两个口袋的配体 CCD 相同，
则该非 test 口袋所在的 **case** 标为 `excluded`（既不参与训练，也不进入检索库）。

产物：split_v6.json（case → train/val/test/excluded）+ 统计打印。

用法：
  python bench/make_v6.py --tm tmp_chains_tm.m8 --split domain_split/split_v5.json \
      --data ../data10k_geo2 --out domain_split/split_v6.json [--tm-thr 0.7]
"""
import argparse
import json
import os
from collections import Counter, defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tm', required=True)
    ap.add_argument('--split', required=True)
    ap.add_argument('--data', default='../data10k_geo2')
    ap.add_argument('--out', required=True)
    ap.add_argument('--tm-thr', type=float, default=0.7)
    a = ap.parse_args()

    meta = json.load(open(f'{a.data}/pockets_meta.json'))['meta']
    split = json.load(open(a.split))
    chain_ccd = defaultdict(set)
    for m in meta:
        for c in (m.get('chains') or []):
            chain_ccd[f"{m['case']}_{c}"].add(m['ccd'] or 'NA')

    hits = defaultdict(list)
    for ln in open(a.tm):
        f = ln.rstrip('\n').split('\t')
        if len(f) < 3:
            continue
        try:
            tm = float(f[2])
        except ValueError:
            continue
        if tm >= a.tm_thr:
            hits[f[0]].append((f[1], tm))

    excl = set()
    nq = nq_leak = 0
    for m in meta:
        if split.get(m['case']) != 'test':
            continue
        nq += 1
        qccd = m['ccd'] or 'NA'
        leak = False
        for c in (m.get('chains') or []):
            for tgt, _tm in hits.get(f"{m['case']}_{c}", ()):
                tc = tgt.rsplit('_', 1)[0]
                if tc == m['case'] or split.get(tc) == 'test':
                    continue
                if qccd in chain_ccd.get(tgt, ()):
                    leak = True
                    excl.add(tc)
        nq_leak += int(leak)

    out = {}
    for c in split:
        out[c] = 'excluded' if c in excl else split[c]
    json.dump(out, open(a.out, 'w'), indent=0)

    # 统计：排除后各组的 case/pocket 数，以及"仍有同 CCD 正例"的 query 数
    grp = [out[m['case']] for m in meta]
    print(f'test pockets={nq}，有"结构+同配体"泄漏={nq_leak}（{100*nq_leak/nq:.1f}%）')
    print('excluded cases:', len(excl), Counter(split.get(c) for c in excl))
    for k in ('train', 'val', 'test', 'excluded'):
        sel = [i for i, g in enumerate(grp) if g == k]
        print(f'  {k:9s} cases={len({meta[i]["case"] for i in sel}):5d} pockets={len(sel):5d}')
    db = [i for i, g in enumerate(grp) if g in ('train', 'val')]
    cnt = Counter(meta[i]['ccd'] or 'NA' for i in db)
    q_idx = [i for i, g in enumerate(grp) if g == 'test' and cnt.get(meta[i]['ccd'] or 'NA', 0) >= 2]
    print(f'  仍可计（库内同 CCD≥2）的 query 口袋：{len(q_idx)} / {len([1 for g in grp if g == "test"])}')
    print('wrote', a.out)


if __name__ == '__main__':
    main()
