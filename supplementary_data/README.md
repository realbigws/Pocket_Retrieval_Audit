# Supplementary Data — Structural near-duplicates confound top-1 rankings in protein pocket retrieval

Companion data and code for the manuscript. `SD13_checksums.tsv` lists sizes and MD5s of all files except itself.

## Contents

| ID | Path | Content |
|---|---|---|
| SD1 | `SD1_splits/` | Split definitions as JSON: sequence-controlled and structure–ligand-controlled splits, alternative seeds, and deletion controls |
| SD2 | `SD2_per_query_metrics.csv` | 1,263 rows × 24 columns: case, site, CCD, ligand class, and per-query R@1 / AUC for A, B, C, AB, BC under the v5 and v6 libraries |
| SD3 | `SD3_benchmark_cards/` | Machine-readable benchmark cards for the Pfam, sequence-controlled, and structure–ligand-controlled splits |
| SD4 | `SD4_masks_footprint.tsv` | Footprint of each mask: removed candidate pairs, removed positives, and affected queries |
| SD5 | `SD5_placebo_p1_pairs.csv` | Same-CCD pairs removed by the coverage-matched deletion control |
| SD6 | `SD6_significance_11934.tsv.gz` | Per-pair p-values and E-values for 52,991 reranking pairs at N_lib = 11,934 |
| SD7 | `SD7_esm_ppl_chains.tsv` | Masked-marginal pseudo-perplexity for 4,173 chains (chain, mean log-probability, length) |
| SD8 | `SD8_stats_tests.csv` | The 90-test family: scope, setting, method, metric, n, clusters, Δ, 95% CI, p, and BH q |
| SD9 | `SD9_dual_half.tsv` | Held-out two-half results (2 halves × 3 libraries × 5 methods) |
| SD10 | `SD10_external_eval_{pps,tmalign}.json` | External scorers evaluated on the fixed candidate pool |
| SD11 | `SD11_*.json` | Conditional rates, ligand-class strata, supervised sequence controls, transitions, TOUGH-M1 results, and deletion controls |
| SD12 | `SD12_code/` | Thirty-seven analysis scripts; `run_all.py` in this directory is the workflow backend, and `reproduce_all.py` in the parent directory is the compatible front end |
| SD13 | `SD13_checksums.tsv` | Size and MD5 of every other file in this directory (81 records) |
| SD14 | `SD14_membership/` | Membership-level test: per-chain UniRef50 membership, pocket strata, and gzipped alignments |

The package contains 82 files in total, including this README and `SD13_checksums.tsv`.

## Quick start

Run from the package root:

```bash
python reproduce_all.py --list
python reproduce_all.py --check
python reproduce_all.py --plan --project-root /path/to/original/project
python reproduce_all.py --run all --project-root /path/to/original/project
python reproduce_all.py --run conditional_rate --dry-run
```

The compatible front end verifies SD13, lists GPU requirements, checks configured inputs, executes stages, and writes `reproduce_out/reproduce_summary.md`. The backend `run_all.py` also supports `--stage`, `--only`, `--skip`, `--keep-going`, and `--force`.

`REPRODUCE.sh` is a compatibility wrapper for the backend.

## Environment

Python 3.11; PyTorch 2.6.0+cu124; ESM 2.0.0 with `esm2_t33_650M_UR50D` weights; mmseqs2; Foldseek commit `427df8a6`; TM-align compiled from the authors' source; RDKit. One GPU per job (V100-32GB).

Machine-specific paths are not hard-coded. Set `project_root` in `reproduce_config.json`, or pass `--project-root`. Optional overrides are available for `data`, `splits`, `hits`, `tm`, `units`, `b`, `c`, `perq`, `perq_v6`, `out`, and `gpu`. `perq` and `perq_v6` are separate keys and must not reuse the same file. External steps require `mmseqs` and TM-align.

## File formats

- `SD1_*/*.json`: `{case: label}` with labels `train` / `val` / `test` / `excluded` / `excluded_p1` / `excluded_p1rank`.
- `SD2`: one row per evaluable query. An empty AUC cell means the query had only one class in the library; an empty R@1 cell means the C/BC embedding was truncated.
- `SD7`: chain identifiers are `case_CHAIN`; sequence-search identifiers use `case|CHAIN`.
- `SD8`: `q_bh` is Benjamini–Hochberg over the whole 90-test family.

## Notes and boundaries

1. The structure–ligand-controlled split is test-set dependent; the files provide the procedure, hit tables, and thresholds, not a fixed unbiased dataset.
2. The structure control uses single-chain TM-align; multichain interface leakage is not covered.
3. The ESM overlap audit combines pseudo-perplexity with UniRef50 membership analysis; neither alone closes the question.
4. The deletion controls match the number of removed positive pairs, not the number of removed top-1 answers; SD11 quantifies that difference.
5. A full run requires the original project data, model checkpoints, helper modules, and external databases. Syntax checks and dry-run do not constitute full reproduction.

## License, citation and archive

Data are released under CC BY 4.0; code under MIT. Please cite the manuscript. Contact: wangsheng@zelixir.com.

Zenodo DOI: <https://doi.org/10.5281/zenodo.25030929>. Files are restricted until publication; an access link is available to editors and reviewers on request. Public code repository: <https://github.com/realbigws/Pocket_Retrieval_Audit>.
