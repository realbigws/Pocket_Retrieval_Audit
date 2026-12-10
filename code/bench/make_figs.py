#!/usr/bin/env python3
"""生成论文 Figure 1（流程）与 Figure 2（泄漏证据）的草图。

输出：wangsheng-docs/figs/fig1_workflow.png、fig2_leakage.png
数据：STRATIFY_v3.json（v3 记忆效应）、leak_dose_split.json（剂量分箱）、日志中的主表数字。
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = '/ssdcache/kimi-local/dev/ps2_runs/ps2_surpass_20261104/pocket_search'
OUT = '/ssdcache/kimi-local/wangsheng-docs/figs'
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans'})


def fig1():
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis('off')

    def box(x, y, w, h, text, fc='#eef3fb', ec='#4a6fa5'):
        p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.06,rounding_size=0.08',
                           fc=fc, ec=ec, lw=1.2)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=7.6, wrap=True)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                                     mutation_scale=12, lw=1.1, color='#333'))

    box(0.15, 2.6, 1.7, 1.0, 'Corpus\n6,000 cases\n14,662 pockets')
    box(2.15, 2.6, 1.7, 1.0, 'Pocket definition\nligand 6.5 Å\nall atoms')
    box(4.15, 2.6, 2.0, 1.0, 'Three-channel audit\nsequence (mmseqs)\nstructure (Foldseek TM)\nligand (CCD/Tanimoto)')
    box(6.55, 2.6, 1.6, 1.0, 'Split v5\npairwise union-find\n0/2,061 ≥20%')
    box(8.45, 2.6, 1.4, 1.0, 'Structure–ligand control\n→ v6 / excluded')
    arrow(1.85, 3.1, 2.15, 3.1)
    arrow(3.85, 3.1, 4.15, 3.1)
    arrow(6.15, 3.1, 6.55, 3.1)
    arrow(8.15, 3.1, 8.45, 3.1)

    box(0.15, 0.9, 2.2, 1.0, 'Library = train ∪ val\n(excluded removed)\nQueries = test', fc='#f7f7ef', ec='#8a7b45')
    box(2.75, 0.9, 2.5, 1.0, 'Two rulers\nR@1 × AUC/mAP/nDCG\naggregate × macro-class', fc='#f7f7ef', ec='#8a7b45')
    box(5.55, 0.9, 2.0, 1.0, 'Masks\ncrossunit / crossfold\nstructural mask', fc='#f7f7ef', ec='#8a7b45')
    box(7.85, 0.9, 1.95, 1.0, 'Release\nbenchmark card\nmd5 + commands', fc='#e9f5ea', ec='#4f8a55')
    arrow(5.3, 2.6, 1.25, 1.92)
    arrow(2.37, 1.4, 2.73, 1.4)
    arrow(5.27, 1.4, 5.53, 1.4)
    arrow(7.57, 1.4, 7.83, 1.4)
    arrow(9.15, 2.6, 8.85, 1.92)

    fig.tight_layout()
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(f'{OUT}/fig1_workflow.{ext}', dpi=200, bbox_inches='tight', pad_inches=0.12)
    plt.close(fig)


def _err(p, n):
    return (p * (1 - p) / max(n, 1)) ** 0.5


def _nvalid(path, m='C'):
    import numpy as np
    d = np.load(path, allow_pickle=True)
    k = f'{m}_exactR1' if f'{m}_exactR1' in d else f'{m}_R1'
    return int(np.isfinite(d[k]).sum())


def fig2():
    v3 = json.load(open(f'{HERE}/STRATIFY_v3.json'))
    dose = json.load(open(f'{HERE}/leak_dose_split.json'))
    n_split = [_nvalid(f'{HERE}/domain_split/split_v5_graded_split_perq.npz'),
               _nvalid(f'{HERE}/sig/perq/v5_split_mask0.7_perq.npz'),
               _nvalid(f'{HERE}/sig/perq/v5_split_mask0.5_perq.npz'),
               _nvalid(f'{HERE}/domain_split/split_v6_bv6_graded_split_perq.npz')]
    n_cu = [_nvalid(f'{HERE}/domain_split/split_v5_graded_crossunitchainclean_perq.npz'),
            _nvalid(f'{HERE}/sig/perq/v5_crossunit_chainclean_mask0.7_perq.npz'),
            _nvalid(f'{HERE}/sig/perq/v5_crossunit_chainclean_mask0.5_perq.npz'),
            _nvalid(f'{HERE}/domain_split/split_v6_graded_crossunitchainclean_perq.npz')]
    n_cf = [_nvalid(f'{HERE}/domain_split/split_v5_graded_crossfold_perq.npz'),
            _nvalid(f'{HERE}/sig/perq/v5_crossfold_mask0.7_perq.npz'),
            _nvalid(f'{HERE}/sig/perq/v5_crossfold_mask0.5_perq.npz'),
            _nvalid(f'{HERE}/domain_split/split_v6_graded_crossfold_perq.npz')]
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.6))

    # (a) v3: R@1 vs identity
    ax = axes[0]
    bins = v3['by_ident']
    xs = [(b['lo'] + b['hi']) / 2 for b in bins]
    for m, c, lab in (('B', '#1f4e79', '3D encoder (B)'), ('C', '#c0504d', 'sequence (C)')):
        ys = [b[f'{m}_R1'] for b in bins]
        es = [_err(y, b['n']) for y, b in zip(ys, bins)]
        ax.errorbar(xs, ys, yerr=es, fmt='o-', color=c, label=lab, capsize=2, elinewidth=.8)
    for x, b in zip(xs, bins):
        ax.text(x, 0.015, f"n={b['n']}", rotation=90, fontsize=5.6, color='#555', ha='center')
    ax.set_xlabel('max sequence identity to library')
    ax.set_ylabel('R@1 (same-CCD)')
    ax.set_title('(a) Old split: memory effect', fontsize=9)
    ax.legend(fontsize=7.5, frameon=False)
    ax.grid(alpha=.25)
    ax.set_ylim(0, 0.85)

    # (b) dose: residual TM bins（分组柱）
    ax = axes[1]
    b = dose['bins']
    xg = np.arange(len(b))
    w = 0.2
    for off, key, col, kw in ((-1.5, 'C5', '#c0504d', {}), (-0.5, 'C6', '#8b2f2b', {'hatch': '//'}),
                              (0.5, 'B5', '#1f4e79', {'alpha': .55}), (1.5, 'B6', '#123a5c', {'alpha': .55, 'hatch': '//'})):
        ys = [x[key] for x in b]
        es = [_err(y, x['n']) for y, x in zip(ys, b)]
        ax.bar(xg + off * w, ys, w, yerr=es, capsize=1.5, error_kw={'lw': .7}, color=col,
               label=dict(C5='C, v5', C6='C, v6', B5='B, v5', B6='B, v6')[key], **kw)
    ax.set_xticks(xg)
    ax.set_xticklabels([f"{x['lo']:.1f}–{x['hi']:.1f}\n(n={x['n']})" for x in b], fontsize=7.5)
    ax.set_xlabel('residual structural leak (max TM, same CCD)')
    ax.set_ylabel('R@1')
    ax.set_title('(b) Dose–response within queries (split)', fontsize=9)
    ax.legend(fontsize=6.5, frameon=False, ncol=2)
    ax.grid(alpha=.2, axis='y')
    ax.set_ylim(0, 0.6)

    # (c) convergence: v5 vs v6
    ax = axes[2]
    sets = [('split', .232, .080, .180, .170), ('crossfold', .145, .079, .172, .190)]
    for i, (name, c5, c6, b5, b6) in enumerate(sets):
        ax.plot([i - .08, i - .08], [c5, c6], '-', color='#c0504d', lw=2)
        ax.plot([i - .08], [c5], 'o', color='#c0504d', alpha=.45)
        ax.plot([i - .08], [c6], 'o', color='#c0504d')
        ax.plot([i + .08, i + .08], [b5, b6], '-', color='#1f4e79', lw=2)
        ax.plot([i + .08], [b5], 'o', color='#1f4e79', alpha=.45)
        ax.plot([i + .08], [b6], 'o', color='#1f4e79')
    ax.axhline(.079, ls=':', color='#8b2f2b', lw=1, alpha=.7)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['split\n(1,263)', 'crossfold\n(662)'])
    ax.set_ylabel('R@1')
    ax.set_title('(c) C converges to a floor; B stable', fontsize=9)
    ax.text(1.45, .086, 'floor ≈ .08', color='#8b2f2b', fontsize=7)
    ax.set_xlim(-.5, 1.6)
    ax.grid(alpha=.25)
    ax.set_ylim(0, .32)
    ax.plot([], [], 'o-', color='#c0504d', label='C'); ax.plot([], [], 'o-', color='#1f4e79', label='B')
    ax.legend(fontsize=7.5, frameon=False, loc='upper right')

    # (d) C after each control, by query scope
    ax = axes[3]
    settings = ['mask 0.7', 'mask 0.5', 'v6']
    scopes = [('split', [.134, .093, .080], '#c0504d'),
              ('crossunit', [.140, .100, .086], '#d98b7a'),
              ('crossfold', [.102, .080, .079], '#8b2f2b')]
    xg = np.arange(len(settings))
    w = 0.26
    nmap = {'split': n_split[1:], 'crossunit': n_cu[1:], 'crossfold': n_cf[1:]}
    for k, (name, vals, col) in enumerate(scopes):
        ns = nmap[name]
        ax.bar(xg + (k - 1) * w, vals, w, color=col, label=name,
               yerr=[_err(v, n) for v, n in zip(vals, ns)], capsize=1.5,
               error_kw={'lw': .7})
    ax.axhline(.085, ls=':', color='gray', lw=1)
    ax.text(2.35, .09, 'floor ≈ .08', color='gray', fontsize=7)
    ax.set_xticks(xg); ax.set_xticklabels(settings, fontsize=8)
    ax.set_ylabel('R@1 (sequence encoder C)')
    ax.set_title('(d) Floor is scope- and control-independent', fontsize=9)
    ax.set_ylim(0, 0.35)
    ax.grid(alpha=.2, axis='y')
    ax.legend(fontsize=6.5, frameon=False, loc='upper right')
    ax.text(-.45, .30, 'B stays .165–.190 in all 9 settings', fontsize=6.5, color='#1f4e79')

    fig.tight_layout()
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(f'{OUT}/fig2_leakage.{ext}', dpi=200, bbox_inches='tight', pad_inches=0.12)
    plt.close(fig)


def fig3():
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))

    # (a) TOUGH-M1 AUC under two pocket constructions
    ax = axes[0]
    # full official list, target-cluster bootstrap 95% CIs
    atom = [('C', .7733, .7623, .7837, '#c0504d'), ('A', .7325, .7219, .7417, '#6b8fb5'),
            ('B', .6080, .5985, .6190, '#1f4e79'), ('comp', .6953, .6876, .7039, '#999'),
            ('natom', .5588, .5503, .5701, '#bbb')]
    xs = np.arange(len(atom))
    vals = [v for _, v, _, _, _ in atom]
    err = [[v - lo for _, v, lo, _, _ in atom], [hi - v for _, v, _, hi, _ in atom]]
    ax.bar(xs, vals, 0.65, color=[c for *_, c in atom], yerr=err, capsize=2.5,
           error_kw=dict(lw=.8, ecolor='#444'))
    ax.set_xticks(xs); ax.set_xticklabels([k for k, *_ in atom], fontsize=7.5)
    ax.set_ylim(0.4, 0.85); ax.set_ylabel('AUC'); ax.grid(alpha=.2, axis='y')
    ax.axhline(.5588, ls=':', color='gray', lw=1)
    ax.set_title('(a) TOUGH-M1, full list (1,051,677 pairs)', fontsize=9)
    # subsample and residue-level values are quoted in the caption/Table 3, not inside the panel

    # (b) ligand-transfer error vs trivial baseline
    ax = axes[1]
    names = ['holo oracle\n(centroid)', 'rigid ICP', 'non-rigid\n(chem)', 'non-rigid\n(shuffled)', 'fpocket\ncentroid']
    vals = [1.79, 2.19, 2.38, 2.27, 3.16]
    cols = ['#4f8a55', '#c0504d', '#8b2f2b', '#d9a3a0', '#999']
    xs = np.arange(len(names))
    ax.bar(xs, vals, 0.6, color=cols)
    ax.set_xticks(xs); ax.set_xticklabels(names, fontsize=6.8)
    ax.set_ylabel('ligand-centre error (Å)'); ax.set_ylim(0, 3.6)
    ax.axhline(1.79, ls=':', color='#4f8a55', lw=1)
    ax.set_title('(b) Transfer loses to a holo-pocket oracle', fontsize=9)
    ax.grid(alpha=.2, axis='y')

    # (c) correspondence feasibility
    ax = axes[2]
    groups = ['top-1\n2.5 Å', 'top-1\n4 Å', 'id<0.6\n2.5 Å', 'id<0.6\n4 Å', 'id≥0.6\n2.5 Å', 'id≥0.6\n4 Å']
    vals = [0.5, 4.5, 21.4, 31.0, 70.1, 77.6]
    xs = np.arange(len(groups))
    cols = ['#c0504d', '#c0504d', '#d9a3a0', '#d9a3a0', '#1f4e79', '#1f4e79']
    ax.bar(xs, vals, 0.6, color=cols)
    ax.set_xticks(xs); ax.set_xticklabels(groups, fontsize=6.3)
    ax.set_ylabel('% queries with ≥10 inliers'); ax.set_ylim(0, 90)
    ax.set_xlabel('right four: same family', fontsize=6.2)
    ax.set_title('(c) Cross-fold correspondence is rare', fontsize=9)
    ax.grid(alpha=.2, axis='y')

    fig.tight_layout()
    fig.subplots_adjust(left=0.07, right=0.995, wspace=0.30)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(f'{OUT}/fig3_external_downstream.{ext}', dpi=200, bbox_inches='tight', pad_inches=0.18)
    plt.close(fig)


if __name__ == '__main__':
    fig1(); fig2(); fig3()
    print('wrote', OUT)
