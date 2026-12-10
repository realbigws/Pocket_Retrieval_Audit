# Pocket-Retrieval Submission Package v4

## Contents

- `Pocket_Retrieval_Manuscript_v4.tex` / `.pdf`: main manuscript (17 pages).
- `Pocket_Retrieval_Supplementary_Information_v4.tex` / `.pdf`: Supplementary Information (21 pages).
- `figs/`: main and supplementary figures referenced by the TeX sources.
- `editable/`: editable SVG source, high-resolution PNG preview and standalone PDF of Figure 1.
- `supplementary_data/`: Supplementary Data SD1–SD14 (83 files, ~7.1 MB), including
  `reproduce_all.py`, the single entry point for all 37 analysis scripts.

## Reproduction

```bash
cd supplementary_data
python reproduce_all.py --check      # verify the archive against SD13 (82/82)
python reproduce_all.py --list       # 37 stages, with GPU requirements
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
- Supplementary Data replaced with the complete repository version (81 files, SD12 = 37
  scripts, SD13 verified 82/82); the earlier copy was stale (64 files, 25 scripts).
- Single-entry reproduction added (`reproduce_all.py` + `reproduce_config.json`), and the
  SI code inventory now lists all 37 scripts.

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
