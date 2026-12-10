# Supplementary Data SD1–SD14

Companion data and code for *Structural near-duplicates confound top-1 rankings in
protein pocket retrieval*.

- **83 files**, ~7.1 MB, checksummed in `SD13_checksums.tsv` (82 entries; the manifest
  itself is not listed).
- **Code**: 37 analysis scripts in `SD12_code/`.
- **Single entry point**: `reproduce_all.py` (this directory).

## Quick start

```bash
python reproduce_all.py --check     # verify every file against SD13 (80/80)
python reproduce_all.py --list      # list the 37 stages with GPU requirements
python reproduce_all.py --plan      # check whether the configured inputs exist
python reproduce_all.py --run all   # run every stage whose inputs are present
python reproduce_all.py --run conditional_rate --dry-run   # print one command
```

`--check` needs nothing but this package. `--run` additionally needs the original
project tree (raw pockets, embeddings, checkpoints) and, for the GPU stages, a
CUDA device; see *Reproduction modes* below.

## Contents

| ID | Content | Notes |
|---|---|---|
| SD1 | Split definitions (`split_v5`, `split_v6`, `placebo_p1`, `placebo_p1rank`) | JSON, one label per complex |
| SD2 | Per-query R@1 and AUC for A/B/C/AB/BC under v5 and v6 | CSV, 1,263 rows |
| SD3 | Machine-readable benchmark cards (`BENCHMARK_CARD_{v3,v5,v6}.{md,json}`) | size, composition, similarity distributions, md5 |
| SD4 | Mask footprints | TSV |
| SD5 | Coverage-matched placebo pairs | CSV |
| SD6 | Per-pair p-values and E-values at `N_lib = 11,934` | TSV.gz |
| SD7 | Masked-marginal pseudo-perplexity per chain | TSV |
| SD8 | The 90-test family with CIs and BH q | CSV |
| SD9 | Held-out two-half replication | TSV |
| SD10 | External scorer evaluations (PPS-align, TM-align) | JSON |
| SD11 | Conditional rates, transitions, supervised-ESM-2 arms, TOUGH-M1 summaries, size-matched controls | JSON |
| SD12 | Analysis code | 37 Python scripts |
| SD13 | Checksums of every file in this package | TSV |
| SD14 | UniRef50 membership, target-side strata, alignments | JSON + TSV.gz |

## Reproduction modes

**Package-only (no external data).**

```bash
python reproduce_all.py --check
```

Verifies the archive. Stages that consume only files inside this package can also be
run directly, for example `--run make_figs` or `--run external_eval` once their input
files are placed under `reproduce_out/`.

**Full (original project tree).** Copy `reproduce_config.json` and point it at the
project root that contains `data10k_geo2/`, `domain_split/`, `runs_b_geo2/`,
`runs_c_v2/`, `tmp_chains_tm.m8` and `bench/`:

```bash
python reproduce_all.py --plan          # shows what is missing
python reproduce_all.py --run all       # dependency order, logs in reproduce_out/logs/
```

GPU stages (PointNet retraining, ESM-2 pseudo-perplexity, supervised head, graded
evaluation) are marked `gpu` in `--list`; set the device with `--gpu 1` or in the
config. Everything else runs on CPU.

## Configuration

`reproduce_config.json` keys: `project_root`, `data`, `splits`, `hits`, `tm`, `units`,
`b`, `c`, `perq`, `out`, `gpu`. Command-line overrides: `--project-root`, `--out`,
`--gpu`.

## Outputs

`--run` writes one log per stage under `reproduce_out/logs/` and a Markdown summary
`reproduce_out/reproduce_summary.md`. Stages are executed in dependency order
(splits → audits → controls → representations → statistics → external validation →
figures); a failing stage does not stop the run unless `--fail-fast` is given.

## Checksums

```bash
python reproduce_all.py --check
# or, with coreutils:
md5sum -c <(awk -F'\t' 'NR>1{print $3"  "$1}' SD13_checksums.tsv)
```

`SD13` records size and MD5 for all 82 other files. MD5 prefixes quoted in the
manuscript: `13ab8585` (sequence-controlled split, `SD1_splits/split_v5.json`) and
`3a5f2c87` (structure–ligand-controlled split, `SD1_splits/split_v6.json`).

## Code inventory (SD12, 37 scripts)

- **Splits and controls**: `make_v6.py`, `benchmark_card.py`, `struct_audit.py`, `stratify.py`, `leak_dose.py`, `eval_struct_mask.py`
- **Conditional rates and transitions**: `conditional_rate.py`, `v1_exact.py`, `pair_level_rate.py`, `pair_level_bydrug.py`, `pair_level_paired.py`, `druglike_strata.py`, `p1c_ci_class.py`
- **Placebo and held-out controls**: `s3_partial_placebo.py`, `dual_half.py`
- **ESM-2 audits**: `esm_ppl_audit.py`, `ppl_targets.py`, `p1c_closure.py`, `esm_membership.py`, `membership_target_side.py`, `supervised_c.py`, `supervised_c_pair.py`, `diag_supc_v6.py`
- **PointNet controls**: `b_seed_spread.py`, `b_datloss_control.py`, `b_datloss_control_draws.py`
- **Statistics**: `null_model.py`, `stats_final.py`
- **Evaluation**: `eval_graded.py`, `eval_v3_cross.py`, `run_tm_pairs.py`, `external_eval.py`
- **External validation**: `tough_full.py`, `tough_full_ci.py`, `tough_overlap_sens.py`, `diag_tm_coverage.py`
- **Figures**: `make_figs.py`

## Notes on code paths

The scripts were written for the original project tree and several still contain the
absolute path of that tree (`PS_ROOT`). `reproduce_all.py` passes `--project-root`
through the configuration and sets `PS_ROOT` in the environment; scripts without a
command-line interface are executed with the project tree on their configured path.
For a different tree, edit `reproduce_config.json` — no code changes are required for
the argparse-based stages.
