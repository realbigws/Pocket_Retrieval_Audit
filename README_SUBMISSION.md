# Pocket-Retrieval Submission Package v4

## Contents

- `Pocket_Retrieval_Manuscript_v4.tex` / `.pdf`: main manuscript (17 pages).
- `Pocket_Retrieval_Supplementary_Information_v4.tex` / `.pdf`: Supplementary Information (21 pages).
- `figs/`: main and supplementary figures referenced by the TeX sources.
- `editable/`: editable SVG source, high-resolution PNG preview and standalone PDF of Figure 1.
- `supplementary_data/`: Supplementary Data SD1–SD14 (82 files, ~7.1 MB), with `run_all.py` as the
  workflow backend and `reproduce_all.py` as the front end.

## Reproduction

```bash
python reproduce_all.py --check      # verify the archive against SD13 (81/81)
python reproduce_all.py --list       # 37 analysis scripts, 52 scheduled tasks
python reproduce_all.py --plan       # what is missing for a full run
python reproduce_all.py --run all    # dependency order, logs in reproduce_out/logs/
```

`--check` needs only this package. `--run` additionally needs the original project tree
(raw pockets, embeddings, checkpoints) and a GPU for the marked stages; paths are set
in `reproduce_config.json` or with `--project-root`. See
`supplementary_data/README.md` for the full description.

## Completed in this version

- Author, affiliation and correspondence: Sheng Wang, Shanghai Zelixir Biotech, Shanghai, China
  (`wangsheng@zelixir.com`).
- Author contributions, competing interests and funding statements added to the main text.
- Data and code availability names Supplementary Data SD1–SD14.
- Abstract reports the supervised 3D encoder as 0.180 → 0.153 (library change only) and
  0.170 after retraining, matching Results and Table 2.
- Supplementary Data is the complete repository version (82 files, SD12 = 37 scripts,
  SD13 verified 81/81), with `run_all.py` as the backend.
- Single-entry reproduction (`reproduce_all.py` front end, `supplementary_data/run_all.py`
  backend, `reproduce_config.json`), identical in the full package and in the SD-only zip.

## Data and DOI

- Analysis code: https://github.com/realbigws/Pocket_Retrieval_Audit
- Data archive (concept DOI, always resolves to the latest version):
  https://doi.org/10.5281/zenodo.25030929 (files restricted until publication).
- Journal-specific items (cover letter, reporting summary) are not included.

## Compilation

```bash
pdflatex Pocket_Retrieval_Manuscript_v4 && pdflatex Pocket_Retrieval_Manuscript_v4
pdflatex Pocket_Retrieval_Supplementary_Information_v4 && pdflatex Pocket_Retrieval_Supplementary_Information_v4
```

No external BibTeX file is required: references are embedded in the manuscript TeX.
