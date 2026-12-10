# Near-duplicate answers decide top-1 leaderboards

Code and data for the manuscript **"Near-duplicate answers decide top-1 leaderboards in pocket retrieval: a three-representation audit"** (manuscript v3, 2026-12).

The repository contains the analysis code, the released splits and benchmark cards, the per-query
results, and the Supplementary Information. Large artefacts (structures, embeddings, weights, per-pair
scores) are not committed; their generation is scripted and their checksums are listed in
`supplementary_data/SD13_checksums.tsv`.

## What the study shows (one paragraph)

Pocket-similarity retrieval is evaluated against a library that is also its training corpus. We measure
three leakage channels (sequence, structure, ligand) and add a structure–ligand control that removes 251
cases. Of the top-1 hits the sequence encoder gets right, **71% are structural near-duplicates** of the
query against **28%** for a learned 3D encoder; a per-query mask removes 9.8 points of top-1, and the
case-level benchmark we release removes 15.2, the extra 5.3 points being a measured coarsening cost.
Ranking quality (AUC) does not change, so the reversal is a statement about library composition rather
than about model quality. Two external scorers without ESM reproduce the collapse.

## Layout

```
manuscript/            manuscript-v3.tex, si-v3.tex, refs, figures, build/check scripts
supplementary_data/    SD1–SD13: splits, per-query metrics, cards, statistics, code, checksums
code/bench/            audit and analysis scripts (cards, v6 split, dose, placebos, ppl, dual-half)
code/eval/             graded evaluation (eval_graded) and cross-scope evaluation (eval_v3_cross)
code/sig/              stratified null model and the 90-test statistics
code/external/         TM-align pair runner and the external-scorer evaluator
data/splits/           split_v5.json, split_v6.json, placebo_p1.json, placebo_p1rank.json
data/cards/            benchmark cards v5/v6 (md + json)
docs/                  design and audit notes (methods protocol, placebo, P1c, dual-half, reviewer reply)
```

## Quick start

```bash
# 0. pre-submission checks (must pass before any commit)
make check

# 1. verify the data package
cd supplementary_data && md5sum -c <(awk -F'\t' 'NR>1{print $3"  "$1}' SD13_checksums.tsv)

# 2. headline numbers without any large file (per-query table only)
python - <<'PY'
import csv, numpy as np
rows = list(csv.DictReader(open('supplementary_data/SD2_per_query_metrics.csv')))
for m in ('A','B','C','AB','BC'):
    v5 = np.mean([float(r[f'{m}_R1_v5']) for r in rows if r[f'{m}_R1_v5'] not in ('','nan')])
    v6 = np.mean([float(r[f'{m}_R1_v6']) for r in rows if r[f'{m}_R1_v6'] not in ('','nan')])
    print(f'{m}: {v5:.3f} -> {v6:.3f}')
PY

# 3. rebuild the manuscript (requires TeX Live; runs the consistency checker first)
cd manuscript && bash build_pdf.sh all
```

## Reproducing from raw structures

The full pipeline needs the PDB-derived corpus, the repaired structures, ESM2 weights and the
embeddings; these are not in the repository (size and licensing). `supplementary_data/REPRODUCE.sh`
lists the exact order in which the released scripts are run, and Supplementary Note S13 documents the
environment, seeds and six known pitfalls. The released inputs are sufficient to reproduce every number
in the paper *after* the per-query metrics stage; the per-query metrics themselves are shipped (SD2), so
the statistical analysis is reproducible without a GPU.

## Data and code availability

- Splits, cards, per-query metrics, statistics, external scores, ppl and code: this repository and
  `supplementary_data/`.
- The corpus and hit tables are available from the authors on request; checksums of the released
  artefacts are in SD13.
- v6 is **transductive**: `excluded` is derived from a given test set. What is released is the procedure
  and thresholds, not a fixed unbiased dataset.

## Boundaries (stated in the paper)

- v6 is clean at TM≥0.7 but retains 11.1% same-ligand pairs at TM≥0.5 (reported, masked).
- The structure control uses single-chain TM-align; multichain interfaces are not covered.
- The ESM pretraining-overlap audit is a pseudo-perplexity proxy; a UniRef50 membership search is not
  included.
- The placebo arms match removed positive pairs, not removed top-1 answers; the conditional rates in
  SD11 quantify that gap.

## Citation

If you use this code or data, please cite the manuscript (see `CITATION.cff`).

## License

Code: MIT (`LICENSE`). Data and documentation: CC BY 4.0 (`LICENSE-DATA`).
