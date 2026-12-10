# Structural near-duplicates confound top-1 rankings in protein pocket retrieval

Code, benchmark package and reproduction scripts for the manuscript
**"Structural near-duplicates confound top-1 rankings in protein pocket retrieval"** (2026).

- **Data and DOI (concept, always resolves to the latest version):**
  https://doi.org/10.5281/zenodo.25030929 — files are restricted until publication.
- **Code (this repository):** https://github.com/realbigws/Pocket_Retrieval_Audit

## What the study shows

Pocket-similarity retrieval is evaluated against a library that is also its training corpus. We audit
three leakage channels (sequence, structure, ligand) and add a structure–ligand control that removes 251
non-test cases. Of the top-1 answers the sequence encoder gets right, **51% are near-duplicates of that
query itself** (TM≥0.7, same CCD), against **8–14%** for a supervised 3D encoder across three seeds; on the
99–109 queries both answer correctly the paired rates are **59–61% versus 14–26%**. A per-query *oracle*
mask removes 9.8 points of top-1, and the deployable case-level release removes 15.2, of which 5.4 are
collateral from 59 non-duplicate answers. Ranking quality (AUC) moves by only +0.006 and +0.005, so the
effect is a statement about *top-1 leaderboards*, not about global ranking. On druglike ligands both
methods fall to the floor after control (.002 versus .007). A supervised sequence head shows that the
near-duplicate reliance is a property of unsupervised retrieval, not of the sequence modality.

## Layout

```
manuscript/                   TeX sources of the manuscript and SI (references embedded)
supplementary_data/           SD1–SD14 (82 files; SD12 = 37 analysis scripts; SD13 = 81 checksums)
reproduce_all.py              single entry point for all 37 analysis stages (backend: supplementary_data/run_all.py)
reproduce_config.json         paths for a full reproduction run
REPRODUCE.sh                  convenience wrapper
code/bench/                   audit and analysis scripts (cards, v6 split, dose, placebos, ppl, dual-half)
code/eval/                    graded evaluation (eval_graded) and cross-scope evaluation (eval_v3_cross)
code/sig/                     stratified null model and the 90-test statistics
code/external/                TM-align pair runner and the external-scorer evaluator
scripts/                      package validation (SD13 checksums, split/card shapes, TeX lint)
data/splits/                  split_v5.json, split_v6.json, placebo arms
data/cards/                   benchmark cards (v3/v5/v6, md + json)
docs/                         hosting and DOI notes
```

Figures and PDFs are not committed here; they ship with the submission/Zenodo package.

## Reproduce

```bash
# verify the data package against SD13 (81/81), no GPU needed
cd supplementary_data && python reproduce_all.py --check

# list the 37 stages, what they need, and the dependency order
python reproduce_all.py --list
python reproduce_all.py --plan
python reproduce_all.py --run all     # needs the original project tree + GPU for marked stages
```

`reproduce_config.json` (or `--project-root`) sets the paths for a full run; logs go to
`reproduce_out/logs/`. Package-level checks:

```bash
make check     # SD13 checksums, split/card shapes, python syntax
```

## Data and DOI

- Analysis code: https://github.com/realbigws/Pocket_Retrieval_Audit
- Data archive (concept DOI): https://doi.org/10.5281/zenodo.25030929
  (restricted until publication; the concept DOI always resolves to the latest version).

## Citation

See `CITATION.cff`. If you use the code or data, please cite the manuscript and the archived dataset.

## License

Code: MIT (`LICENSE`). Data: CC BY 4.0 (`LICENSE-DATA`).
