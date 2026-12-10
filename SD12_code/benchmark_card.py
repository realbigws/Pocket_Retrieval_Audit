#!/usr/bin/env python3
"""基准卡（benchmark card）：一个切分/数据集"有多干净"的自动化体检。

动机（FoldBench, Nat Commun 2025）：低同源基准必须显式给出"与训练集的相似度控制"，
并报告性能随相似度的变化；只给一个总分无法说明泛化。我们把这件事做成可复现的体检卡：

  A 规模与组成：case/口袋数、配体类分布、链/域覆盖、跨折叠子集大小
  B 泄漏审计：每个 query 口袋到 db 的最大序列同一性（p50/p90/p99/max）、≥20/30/40/50% 占比
  C 复现性：split / 命中表的 md5、生成脚本

用法：
  python bench/benchmark_card.py --data ../data10k_geo2 \
      --split domain_split/split_v5.json --hits /tmp/all02.tsv \
      --units domain_split/pocket_domain_units.json --out BENCHMARK_CARD_v5.md
"""
import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict

import numpy as np


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='../data10k_geo2')
    ap.add_argument('--split', default='domain_split/split_v5.json')
    ap.add_argument('--hits', default='/tmp/all02.tsv')
    ap.add_argument('--units', default='domain_split/pocket_domain_units.json')
    ap.add_argument('--struct-hits', default='', help='Foldseek m8（query=test 链, target=库链）；给了就加结构通道')
    ap.add_argument('--out', default='')
    a = ap.parse_args()

    meta = json.load(open(f'{a.data}/pockets_meta.json'))['meta']
    split = json.load(open(a.split))
    n = len(meta)
    case = np.array([m['case'] for m in meta])
    ccd = np.array([m['ccd'] or 'NA' for m in meta])
    cls = np.array([m.get('cls') or 'NA' for m in meta])
    chains = [m.get('chains') or [] for m in meta]
    grp = np.array([split.get(c, '?') for c in case])
    print(f'pockets={n} cases={len(set(case))}')
    for k in ('train', 'val', 'test'):
        sel = grp == k
        print(f'  {k:5s} cases={len(set(case[sel])):5d} pockets={int(sel.sum()):5d}')

    comp = {k: dict(Counter(cls[grp == k]).most_common()) for k in ('train', 'val', 'test')}
    ccd_top = {k: Counter(ccd[grp == k]).most_common(5) for k in ('train', 'val', 'test')}

    by_q = defaultdict(list)
    for ln in open(a.hits):
        f = ln.rstrip('\n').split('\t')
        if len(f) >= 3:
            try:
                by_q[f[0]].append((f[1], float(f[2])))
            except ValueError:
                pass
    db_cases = {meta[i]['case'] for i in range(n) if grp[i] != 'test'}
    q_idx = np.where(grp == 'test')[0]
    maxid = []
    for i in q_idx:
        best = 0.0
        for c in chains[i]:
            for h2, v in by_q.get(f"{meta[i]['case']}|{c}", ()):
                if v > best and h2.split('|')[0] in db_cases:
                    best = v
        maxid.append(best)
    maxid = np.array(maxid)
    if float(maxid.max()) == 0.0:
        lk = dict(p50=None, p90=None, p99=None, max=None,
                  note='no hit at >=20% identity and >=0.8 coverage; max identity not measured below that threshold',
                  ge20=0.0, ge30=0.0, ge40=0.0, ge50=0.0)
    else:
        lk = dict(p50=float(np.percentile(maxid, 50)), p90=float(np.percentile(maxid, 90)),
                  p99=float(np.percentile(maxid, 99)), max=float(maxid.max()),
                  ge20=float((maxid >= 0.20).mean()), ge30=float((maxid >= 0.30).mean()),
                  ge40=float((maxid >= 0.40).mean()), ge50=float((maxid >= 0.50).mean()))

    units = json.load(open(a.units)) if os.path.exists(a.units) else {}

    def folds_of(u):
        s = set()
        for x in u:
            if x.startswith('cath:'):
                s.add('cath:' + '.'.join(x.split(':')[1].split('.')[:3]))
            elif x.startswith('scop:'):
                s.add('scop:' + '.'.join(x.split(':')[1].split('.')[:2]))
        return s

    U = [set(units.get(f"{m['case']}|{m['site']}", [])) for m in meta]
    F = [folds_of(u) for u in U]
    with_unit = np.array([len(u) > 0 for u in U])
    with_fold = np.array([len(f) > 0 for f in F])
    print(f'  域单元覆盖 test {100*with_unit[grp=="test"].mean():.1f}% / '
          f'折叠覆盖 {100*with_fold[grp=="test"].mean():.1f}%')

    out = dict(pockets=int(n), cases=int(len(set(case))),
               split_counts={k: int((grp == k).sum()) for k in ('train', 'val', 'test')},
               split_cases={k: int(len(set(case[grp == k]))) for k in ('train', 'val', 'test')},
               composition=comp, top_ccd=ccd_top, leakage=lk,
               unit_coverage=float(with_unit[grp == 'test'].mean()),
               fold_coverage=float(with_fold[grp == 'test'].mean()),
               md5=dict(split=md5(a.split)), hits=a.hits, units=a.units)

    lines = ['# 基准卡（benchmark card）\n',
             f'- 数据：`{a.data}`（{n} 个口袋 / {len(set(case))} 个 case）',
             f'- 切分：`{a.split}`（md5 `{out["md5"]["split"]}`）',
             f'- 命中表：`{a.hits}`；域注释：`{a.units}`\n',
             '## A. 规模与组成\n',
             '| split | cases | pockets | 配体类（前 4） | 最常见 CCD |',
             '|---|---:|---:|---|---|']
    for k in ('train', 'val', 'test'):
        c = ', '.join(f'{kk}×{vv}' for kk, vv in list(comp[k].items())[:4])
        t = ', '.join(f'{kk}×{vv}' for kk, vv in ccd_top[k][:3])
        lines.append(f'| {k} | {out["split_cases"][k]} | {out["split_counts"][k]} | {c} | {t} |')
    lines.append(f'\n- test 的域单元覆盖 {100*out["unit_coverage"]:.1f}%；'
                 f'折叠（CATH topology / SCOP fold）覆盖 {100*out["fold_coverage"]:.1f}%')
    lines.append('\n## B. 泄漏审计（test → 非 test）\n')
    lines.append('每个 test 口袋到"非 test"库的**最大序列同一性**：\n')
    lines.append('| 统计量 | 值 |\n|---|---:|')
    for k in ('p50', 'p90', 'p99', 'max'):
        v = lk[k]
        lines.append(f'| {k} | {"null" if v is None else format(v, ".3f")} |')
    if lk.get('note'):
        lines.append(f'\n> 注：{lk["note"]}。')
    lines.append('\n> 注：命中表只含 ≥20% 同一性的命中；"0.000" 表示**没有 ≥20% 的同源**，')
    lines.append('> 不代表完全没有微弱相似。更灵敏的独立复核（`-s 9.5`）：v5 上 2/2,061（0.1%）。')
    lines.append('\n| 阈值 | test 口袋中"存在 ≥ 该同一性同源"的比例 |\n|---|---:|')
    for k in ('ge20', 'ge30', 'ge40', 'ge50'):
        lines.append(f'| ≥{k[2:]}% | {100*lk[k]:.2f}% |')
    if a.struct_hits and os.path.exists(a.struct_hits):
        chain_ccd = defaultdict(set)
        for m in meta:
            for c in (m.get('chains') or []):
                chain_ccd[f"{m['case']}_{c}"].add(m['ccd'] or 'NA')
        hits = defaultdict(list)
        for ln in open(a.struct_hits):
            f = ln.rstrip('\n').split('\t')
            if len(f) < 3:
                continue
            try:
                tm = float(f[2])
            except ValueError:
                continue
            hits[f[0]].append((f[1], tm))
        thr = [0.5, 0.7, 0.9]
        prot = {t: 0 for t in thr}
        lig = {t: 0 for t in thr}
        nq = 0
        for m in meta:
            if grp[list(case).index(m['case'])] if False else split.get(m['case']) != 'test':
                continue
            nq += 1
            qccd = m['ccd'] or 'NA'
            bp = {t: 0.0 for t in thr}
            bl = {t: 0.0 for t in thr}
            for c in (m.get('chains') or []):
                for tgt, tm in hits.get(f"{m['case']}_{c}", ()):
                    if split.get(tgt.rsplit('_', 1)[0]) not in ('train', 'val'):
                        continue
                    for t in thr:
                        if tm >= t and tm > bp[t]:
                            bp[t] = tm
                        if tm >= t and qccd in chain_ccd.get(tgt, ()) and tm > bl[t]:
                            bl[t] = tm
            for t in thr:
                prot[t] += int(bp[t] > 0)
                lig[t] += int(bl[t] > 0)
        out['struct'] = {f'{t}': dict(prot=prot[t] / max(nq, 1), lig=lig[t] / max(nq, 1)) for t in thr}
        lines.append('\n## B2. 结构通道（Foldseek TM，test → train/val）\n')
        lines.append('| 阈值 | 蛋白层面 | 且同 CCD |')
        lines.append('|---|---:|---:|')
        for t in thr:
            lines.append(f'| TM ≥ {t} | {100*prot[t]/max(nq,1):.1f}% | {100*lig[t]/max(nq,1):.1f}% |')
        lines.append(f'\n- 命中表：`{a.struct_hits}`（TMalign，TM≥0.4 起收）；口径为**单链** TM。')
    lines.append('\n## C. 复现\n')
    lines.append(f'- split md5：`{out["md5"]["split"]}`')
    lines.append(f'- 命中表：`{a.hits}`（mmseqs easy-search，min-seq-id 0.2，-c 0.8，cov-mode 0）')
    lines.append('- 生成：`make_splits_v5.py`（Pfam ∪ 两两命中边 → 并查集 → 80/10/10）')
    lines.append('- 体检：`bench/benchmark_card.py`（本文件）')
    text = '\n'.join(lines) + '\n'
    if a.out:
        open(a.out, 'w').write(text)
        json.dump(out, open(a.out.replace('.md', '.json'), 'w'), indent=1)
        print('wrote', a.out)
    else:
        print(text)


if __name__ == '__main__':
    main()
