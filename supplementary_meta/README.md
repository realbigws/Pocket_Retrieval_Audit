# Supplementary Data — Near-duplicate answers decide top-1 leaderboards in pocket retrieval

Companion data and code for the manuscript *"Near-duplicate answers decide top-1 leaderboards in pocket retrieval: a leakage audit with three
representations"*. Every number in the main text and in the Supplementary
Information is produced by the files below; `SD13_checksums.tsv` lists sizes and MD5s of all of them.

## Contents

| ID | Path | Content |
|---|---|---|
| SD1 | `SD1_splits/` | Split definitions as JSON, one label per case: `split_v5.json` (sequence control), `split_v6.json` (+ structure–ligand control), `placebo_p1.json` (coverage-matched placebo), `placebo_p1rank.json` (rank-selected placebo) |
| SD2 | `SD2_per_query_metrics.csv` | 1,263 rows × 24 columns: case, site, CCD, ligand class, and per-query R@1 / AUC for A, B, C, AB, BC under the v5 and v6 libraries |
| SD3 | `SD3_benchmark_cards/` | Machine-readable benchmark cards (`BENCHMARK_CARD_{v3,v5,v6}.{md,json}`): size, composition, maximal-identity and maximal-TM distributions, coverage, md5 |
| SD4 | `SD4_masks_footprint.tsv` | Footprint of each mask: removed candidate pairs, removed positives, affected queries |
| SD5 | `SD5_placebo_p1_pairs.csv` | Same-CCD pairs removed by the coverage-matched placebo arm |
| SD6 | `SD6_significance_11934.tsv.gz` | Per-pair p-value and E-value for 52,991 reranking pairs at N_lib = 11,934 |
| SD7 | `SD7_esm_ppl_chains.tsv` | Masked-marginal pseudo-perplexity for 4,173 chains (chain, mean log-probability, length) |
| SD8 | `SD8_stats_tests.csv` | The 90-test family: scope, setting, method, metric, n, clusters, Δ, 95% CI, p, BH q |
| SD9 | `SD9_dual_half.tsv` | Held-out two-half results (2 halves × 3 libraries × 5 methods) |
| SD10 | `SD10_external_eval_{pps,tmalign}.json` | External scorers (PPS-align, TM-align) evaluated on the fixed candidate pool |
| SD11 | `SD11_{conditional_rate,pair_level_rate,pair_level_byclass,supervised_c,supervised_c_pair,v1_exact,s3_partial,tough_full_auc,tough_full_ci,tough_chain_overlap}.json` | Case- and pair-level conditional rates, ligand-class strata, supervised sequence control, 1→0 / 0→1 transitions, the 98-query partial placebo, and full TOUGH-M1 AUCs |
| SD12 | `SD12_code/` | Twenty-five analysis scripts (Python) |
| SD13 | `SD13_checksums.tsv` | Size and MD5 of every file in this directory |
| SD14 | `SD14_membership/` | Membership-level test: per-chain UniRef50 membership (`chain_membership.json`), pocket strata (`pocket_strat.json`), gzipped alignments (`hits_vs_uniref50.m8.gz`) |

## Environment

Python 3.11; PyTorch 2.6.0+cu124; ESM 2.0.0 with `esm2_t33_650M_UR50D` weights; mmseqs2; Foldseek
commit `427df8a6`; TM-align compiled from the authors' source; RDKit. One GPU per job (V100-32GB).

## Quick start

```bash
# requires bash (uses process substitution)
# 1. checksums
md5sum -c <(awk -F'\t' 'NR>1{print $3"  "$1}' SD13_checksums.tsv)

# 2. per-query table -> headline numbers (no GPU required)
python - <<'PY'
import csv, numpy as np
r = list(csv.DictReader(open('SD2_per_query_metrics.csv')))
for m in ('A','B','C','AB','BC'):
    for lib in ('v5','v6'):
        v = [float(x[f'{m}_R1_{lib}']) for x in r if x[f'{m}_R1_{lib}'] not in ('','nan')]
        print(m, lib, 'R@1 = %.3f (n=%d)' % (np.mean(v), len(v)))
PY
```

## File formats

- `SD1_*/*.json`: `{case: label}` with labels `train` / `val` / `test` / `excluded` /
  `excluded_p1` / `excluded_p1rank`.
- `SD2`: one row per countable query. An empty AUC cell means the query had only one class in the
  library (no positive or no negative) and the Mann--Whitney statistic is undefined; an empty R@1 cell
  means the C/BC embedding was truncated (ESM rule).
- `SD7`: chain identifiers are `case_CHAIN`; sequence-search identifiers use `case|CHAIN`.
- `SD8`: `q_bh` is Benjamini–Hochberg over the whole 90-test family.

## Notes and boundaries

1. v6 is derived from a given test set (transductive); the files here are the procedure, hit tables and
   thresholds, not a fixed unbiased dataset.
2. The structure control uses single-chain TM-align; multichain interface leakage is not covered.
3. The ESM overlap audit combines a pseudo-perplexity proxy (SD7) with a membership-level UniRef50 search (SD14); neither alone closes the question.
4. The placebo arms match the number of removed positive pairs, not the number of removed top-1 answers;
   the conditional rates in SD11 quantify that difference.

## License and citation

Data are released under CC BY 4.0; code under MIT. Please cite the manuscript. Contact:
wangsheng (kimi-local master) for questions about the pipeline.
