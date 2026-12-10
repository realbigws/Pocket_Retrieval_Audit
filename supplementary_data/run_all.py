#!/usr/bin/env python3
"""Unified workflow entry point for the 37 analysis scripts in SD12_code.

The driver constructs an isolated runtime workspace, links inputs from the original
project, executes tasks in dependency order, records logs and supports dry-run,
stage selection, environment checks and resume. It uses only the Python standard
library. A full run requires the original project tree; the packaged derived data
are not a substitute for source features, model checkpoints or external databases.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
CODE_DIR = PACKAGE / "SD12_code"
RUNTIME = PACKAGE / ".workflow_runtime"


@dataclass(frozen=True)
class Task:
    id: str
    script: str
    stage: str
    args: tuple[str, ...] = ()
    cwd: str = "root"
    needs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    commands: tuple[tuple[str, ...], ...] = ()
    tools: tuple[str, ...] = ()
    gpu: bool = False


def T(id, script, stage, args=(), cwd="root", needs=(), outputs=(), commands=(), tools=(), gpu=False):
    return Task(id, script, stage, tuple(args), cwd, tuple(needs), tuple(outputs), tuple(commands), tuple(tools), gpu)


TASKS = [
    T("make_v6", "make_v6.py", "splits",
      ["--tm", "tmp_chains_tm.m8", "--split", "domain_split/split_v5.json",
       "--data", "data10k_geo2", "--out", "domain_split/split_v6.json"], "root",
      ["tmp_chains_tm.m8", "domain_split/split_v5.json"], ["domain_split/split_v6.json"]),
    T("card_v3", "benchmark_card.py", "splits",
      ["--data", "data10k_v2", "--split", "domain_split/split_v3.json", "--hits", "all02.tsv",
       "--units", "domain_split/pocket_domain_units.json", "--struct-hits", "tmp_chains_tm.m8",
       "--out", "BENCHMARK_CARD_v3.md"], "root",
      ["data10k_v2/pockets_meta.json", "domain_split/split_v3.json", "all02.tsv"],
      ["BENCHMARK_CARD_v3.md", "BENCHMARK_CARD_v3.json"]),
    T("card_v5", "benchmark_card.py", "splits",
      ["--data", "data10k_geo2", "--split", "domain_split/split_v5.json", "--hits", "all02.tsv",
       "--units", "domain_split/pocket_domain_units.json", "--struct-hits", "tmp_chains_tm.m8",
       "--out", "BENCHMARK_CARD_v5.md"], "root",
      ["data10k_geo2/pockets_meta.json", "domain_split/split_v5.json", "all02.tsv"],
      ["BENCHMARK_CARD_v5.md", "BENCHMARK_CARD_v5.json"]),
    T("card_v6", "benchmark_card.py", "splits",
      ["--data", "data10k_geo2", "--split", "domain_split/split_v6.json", "--hits", "all02.tsv",
       "--units", "domain_split/pocket_domain_units.json", "--struct-hits", "tmp_chains_tm.m8",
       "--out", "BENCHMARK_CARD_v6.md"], "root",
      ["data10k_geo2/pockets_meta.json", "domain_split/split_v6.json", "all02.tsv"],
      ["BENCHMARK_CARD_v6.md", "BENCHMARK_CARD_v6.json"]),
    T("struct_audit", "struct_audit.py", "splits",
      ["--hits", "tmp_chains_tm.m8", "--data", "data10k_geo2",
       "--split", "domain_split/split_v5.json", "--out", "STRUCT_AUDIT_v5.md"], "root",
      ["tmp_chains_tm.m8", "data10k_geo2/pockets_meta.json"], ["STRUCT_AUDIT_v5.md", "STRUCT_AUDIT_v5.json"]),
    T("eval_v3_cross", "eval_v3_cross.py", "metrics",
      ["--data", "data10k_v2", "--b", "runs_b_v3", "--c", "runs_c_v2",
       "--split", "domain_split/split_v3.json", "--units", "domain_split/pocket_domain_units.json",
       "--chiral", "chiral_feats.npz"], "root",
      ["data10k_v2/pockets_meta.json", "runs_b_v3/pointnet.pt", "runs_c_v2/esm_emb.npz",
       "domain_split/split_v3.json"]),
]

# Graded retrieval metrics for the family-level and both controlled splits.
TASKS.append(T("eval_v3_graded", "eval_graded.py", "metrics",
    ["--data", "data10k_v2", "--b", "runs_b_v3", "--c", "runs_c_v2",
     "--split", "domain_split/split_v3.json", "--units", "domain_split/pocket_domain_units.json",
     "--smiles", "ps2_link/ccd_smiles.json", "--modes", "split", "--gpu", "0"], "root",
    ["data10k_v2/pockets_meta.json", "runs_b_v3/pointnet.pt", "runs_c_v2/esm_emb.npz",
     "domain_split/split_v3.json", "ps2_link/ccd_smiles.json"],
    ["domain_split/split_v3_graded_split_perq.npz"]))

for tag, split, bdir in (("v5", "split_v5", "runs_b_geo2"), ("v6", "split_v6", "runs_b_geo2v6")):
    for mode, outname in (("split", "split"), ("crossunit+chainclean", "crossunitchainclean"), ("crossfold", "crossfold")):
        TASKS.append(T(f"eval_{tag}_{outname}", "eval_graded.py", "metrics",
            ["--data", "data10k_geo2", "--b", bdir, "--c", "runs_c_v2",
             "--split", f"domain_split/{split}.json", "--units", "domain_split/pocket_domain_units.json",
             "--smiles", "ps2_link/ccd_smiles.json", "--modes", mode, "--gpu", "0"], "root",
            ["data10k_geo2/pockets_meta.json", f"{bdir}/pointnet.pt", "runs_c_v2/esm_emb.npz",
             f"domain_split/{split}.json", "ps2_link/ccd_smiles.json"],
            [f"domain_split/{split}_graded_{outname}_perq.npz"]))

for mode, short in (("split", "split"), ("crossunit+chainclean", "crossunit_chainclean"), ("crossfold", "crossfold")):
    for thr in ("0.7", "0.5"):
        TASKS.append(T(f"mask_{short}_{thr}", "eval_struct_mask.py", "metrics",
            ["--data", "data10k_geo2", "--split", "domain_split/split_v5.json", "--tm", "tmp_chains_tm.m8",
             "--b", "runs_b_geo2v6", "--c", "runs_c_v2", "--thr", thr, "--mode", mode,
             "--units", "domain_split/pocket_domain_units.json", "--gpu", "1",
             "--out", f"sig/perq/v5_{short}_mask{thr}_perq.npz"], "root",
            ["data10k_geo2/pockets_meta.json", "runs_b_geo2v6/pointnet.pt", "runs_c_v2/esm_emb.npz",
             "tmp_chains_tm.m8", "domain_split/split_v5.json"],
            [f"sig/perq/v5_{short}_mask{thr}_perq.npz"]))

TASKS += [
    T("stratify_v3", "stratify.py", "stratify",
      ["--perq", "domain_split/split_v3_graded_split_perq.npz", "--tm", "tmp_chains_tm.m8",
       "--hits", "all02.tsv", "--data", "data10k_v2", "--split", "domain_split/split_v3.json",
       "--out", "STRATIFY_v3.md"], "root",
      ["domain_split/split_v3_graded_split_perq.npz", "tmp_chains_tm.m8", "data10k_v2/pockets_meta.json"],
      ["STRATIFY_v3.md", "STRATIFY_v3.json"]),
    T("stratify_v5", "stratify.py", "stratify",
      ["--perq", "domain_split/split_v5_graded_split_perq.npz", "--tm", "tmp_chains_tm.m8",
       "--hits", "all02.tsv", "--data", "data10k_geo2", "--split", "domain_split/split_v5.json",
       "--out", "STRATIFY_v5.md"], "root",
      ["domain_split/split_v5_graded_split_perq.npz", "tmp_chains_tm.m8", "data10k_geo2/pockets_meta.json"],
      ["STRATIFY_v5.md", "STRATIFY_v5.json"]),
    T("leak_dose", "leak_dose.py", "stratify",
      ["--v5perq", "domain_split/split_v5_graded_split_perq.npz",
       "--v6perq", "domain_split/split_v6_bv6_graded_split_perq.npz", "--hits", "tmp_chains_tm.m8",
       "--split", "domain_split/split_v5.json", "--data", "data10k_geo2", "--out", "leak_dose_split.json"], "root",
      ["domain_split/split_v5_graded_split_perq.npz", "domain_split/split_v6_bv6_graded_split_perq.npz",
       "tmp_chains_tm.m8", "data10k_geo2/pockets_meta.json"], ["leak_dose_split.json"]),
    T("conditional_rate", "conditional_rate.py", "controls", ["--gpu", "1"], "root",
      ["data10k_geo2/pockets_meta.json", "domain_split/split_v5.json", "domain_split/split_v6.json"],
      ["bench/conditional_rate.json"]),
    T("v1_exact", "v1_exact.py", "controls", [], "root",
      ["data10k_geo2/pockets_meta.json", "domain_split/split_v5.json", "domain_split/split_v6.json"]),
    T("s3_partial", "s3_partial_placebo.py", "controls", ["--gpu", "1"], "root",
      ["data10k_geo2/pockets_meta.json", "tmp_chains_tm.m8"], ["bench/s3_partial_placebo.json"]),
    T("dual_half", "dual_half.py", "controls",
      ["--data", "data10k_geo2", "--b", "runs_b_geo2", "--c", "runs_c_v2",
       "--split", "domain_split/split_v5.json", "--tm", "tmp_chains_tm.m8", "--gpu", "1"], "root",
      ["data10k_geo2/pockets_meta.json", "runs_b_geo2/pointnet.pt", "runs_c_v2/esm_emb.npz",
       "tmp_chains_tm.m8"], ["bench/dual_half_20261207.json", "bench/dual_half_20261207.md"]),
    T("b_datloss_control", "b_datloss_control.py", "controls", [], "root",
      ["data10k_geo2/pockets_meta.json", "domain_split/split_v5.json", "domain_split/split_v6.json"], [],
      commands=(("{script}", "train", "--seed", "17", "--epochs", "80", "--gpu", "1"),
                ("{script}", "eval", "--seed", "17", "--epochs", "80", "--gpu", "1"))),
    T("b_datloss_draws", "b_datloss_control_draws.py", "controls", [], "root",
      ["data10k_geo2/pockets_meta.json", "domain_split/split_v5.json", "domain_split/split_v6.json"],
      ["bench/b_datloss_control_draws.json"]),
    T("b_seed_spread", "b_seed_spread.py", "controls", [], "root",
      ["data10k_geo2/pockets_meta.json", "runs_b_geo2/pointnet.pt", "runs_b_geo2v6/pointnet.pt",
       "runs_b_v5_s23/pointnet.pt", "runs_b_v5_s29/pointnet.pt",
       "runs_b_v6_s23/pointnet.pt", "runs_b_v6_s29/pointnet.pt"], ["bench/b_seed_spread.json"]),
    T("pair_level_rate", "pair_level_rate.py", "controls", [], "root",
      ["data10k_geo2/pockets_meta.json", "runs_b_geo2/pointnet.pt", "runs_c_v2/esm_emb.npz",
       "tmp_chains_tm.m8"], ["bench/pair_level_rate.json"]),
    T("pair_level_bydrug", "pair_level_bydrug.py", "controls", [], "root",
      ["data10k_geo2/pockets_meta.json", "tmp_chains_tm.m8"], ["bench/pair_level_byclass.json"]),
    T("druglike_strata", "druglike_strata.py", "stratify", [], "root",
      ["domain_split/split_v5_graded_split_perq.npz", "domain_split/split_v6_bv6_graded_split_perq.npz"]),
    T("pair_level_paired", "pair_level_paired.py", "controls", [], "root",
      ["data10k_geo2/pockets_meta.json", "runs_b_geo2/pointnet.pt", "runs_c_v2/esm_emb.npz",
       "tmp_chains_tm.m8"], ["bench/pair_level_paired.json"]),
    T("p1c_closure", "p1c_closure.py", "controls", ["--gpu", "1"], "root",
      ["bench/esm_ppl_chains.json"], ["bench/p1c_closure.json"]),
    T("p1c_ci_class", "p1c_ci_class.py", "controls", [], "root",
      ["bench/esm_ppl_chains.json"], ["bench/p1c_ci_class.json"]),
]

TASKS += [
    T("esm_ppl", "esm_ppl_audit.py", "pretraining",
      ["ppl", "--gpu", "1", "--k", "12", "--query-only", "--lib-sample", "2000"], "root",
      ["data10k_geo2/pockets_meta.json"], ["bench/esm_ppl_chains.json"]),
    T("ppl_targets", "ppl_targets.py", "pretraining", [], "root",
      ["bench/esm_ppl_chains.json", "runs_c_v2/esm_emb.npz"], ["bench/esm_ppl_chains_plus_targets.json"]),
    T("esm_membership", "esm_membership.py", "pretraining", [], "root",
      ["data10k_geo2/pockets_meta.json", "refs/uref50DB", "domain_split/split_v5_graded_split_perq.npz"],
      ["bench/esm_membership.json"], tools=("mmseqs",),
      commands=(("{script}", "fasta", "--out", "refs/chains_c.fasta"),
                ("mmseqs", "createdb", "refs/chains_c.fasta", "refs/chainsDB"),
                ("mmseqs", "search", "refs/chainsDB", "refs/uref50DB", "refs/hits", "refs/tmp",
                 "-s", "7.5", "--max-seqs", "10", "-e", "1e-3", "--threads", "64"),
                ("mmseqs", "convertalis", "refs/chainsDB", "refs/uref50DB", "refs/hits", "refs/hits.m8",
                 "--format-output", "query,target,fident,alnlen,qlen,tlen,evalue,bits"),
                ("{script}", "classify", "--m8", "refs/hits.m8", "--out", "bench/esm_membership.json"),
                ("{script}", "strat", "--membership", "bench/esm_membership.json"))),
    T("membership_target_side", "membership_target_side.py", "pretraining", [], "root",
      ["bench/esm_membership.json", "refs/chains_c.fasta", "runs_c_v2/esm_emb.npz"],
      ["bench/membership_target_side.json"]),
    T("null_model", "null_model.py", "significance",
      ["--null", "pps/scores_null_v5.tsv", "--rerank", "pps/scores_v5.tsv", "--nlib", "90276"], "root",
      ["pps/scores_null_v5.tsv", "pps/scores_v5.tsv"]),
    T("stats_final", "stats_final.py", "significance", [], "root",
      ["domain_split/split_v5_graded_split_perq.npz", "domain_split/split_v6_bv6_graded_split_perq.npz",
       "sig/perq/v5_split_mask0.7_perq.npz", "sig/perq/v5_split_mask0.5_perq.npz",
       "domain_split/split_v5_graded_crossunitchainclean_perq.npz",
       "domain_split/split_v6_graded_crossunitchainclean_perq.npz",
       "sig/perq/v5_crossunit_chainclean_mask0.7_perq.npz",
       "sig/perq/v5_crossunit_chainclean_mask0.5_perq.npz",
       "domain_split/split_v5_graded_crossfold_perq.npz", "domain_split/split_v6_graded_crossfold_perq.npz",
       "sig/perq/v5_crossfold_mask0.7_perq.npz", "sig/perq/v5_crossfold_mask0.5_perq.npz"]),
    T("tough_full", "tough_full.py", "external", [], "root",
      ["tough_feats.npz", "tough_emb_b.npz", "tough_emb_c.npz",
       "tough/TOUGH-M1_positive.list", "tough/TOUGH-M1_negative.list"],
      ["tough_full_auc.json", "tough_overlap.json"]),
    T("tough_full_ci", "tough_full_ci.py", "external", [], "root",
      ["tough_feats.npz", "tough_emb_b.npz", "tough_emb_c.npz",
       "tough/TOUGH-M1_positive.list", "tough/TOUGH-M1_negative.list"], ["tough_full_ci.json"]),
    T("tough_overlap_sens", "tough_overlap_sens.py", "external", [], "root",
      ["tough_feats.npz", "tough_emb_b.npz", "tough_emb_c.npz",
       "tough/TOUGH-M1_positive.list", "tough/TOUGH-M1_negative.list"],
      ["bench/tough_overlap_sensitivity.json"]),
    T("run_tm_pairs", "run_tm_pairs.py", "external",
      ["tm/pairs_v5.tsv", "tm/scores_tm_v5.tsv", "48"], "root",
      ["tm/pairs_v5.tsv", "fs/single"], ["tm/scores_tm_v5.tsv"], tools=("TMalign",)),
    T("external_pps", "external_eval.py", "external",
      ["--scores", "pps/scores_v5.tsv", "--name", "PPS", "--tag", "pps"], "root",
      ["pps/scores_v5.tsv", "data10k_geo2/pockets_meta.json", "runs_b_geo2v6/pointnet.pt",
       "runs_c_v2/esm_emb.npz"], ["pps/external_eval_pps.json"]),
    T("external_tm", "external_eval.py", "external",
      ["--scores", "tm/scores_tm_v5.tsv", "--name", "TM", "--tag", "tmalign"], "root",
      ["tm/scores_tm_v5.tsv", "data10k_geo2/pockets_meta.json", "runs_b_geo2v6/pointnet.pt",
       "runs_c_v2/esm_emb.npz"], ["tm/external_eval_tmalign.json"]),
    T("supervised_c", "supervised_c.py", "supervision", [], "root",
      ["data10k_geo2/pockets_meta.json", "runs_c_v2/esm_emb.npz"], ["bench/supervised_c.json"]),
    T("supervised_c_pair", "supervised_c_pair.py", "supervision",
      ["--gpu", "1", "--out", "bench/supervised_c_pair.json"], "root",
      ["data10k_geo2/pockets_meta.json", "runs_c_v2/esm_emb.npz", "tmp_chains_tm.m8"],
      ["bench/supervised_c_pair.json"]),
    T("diag_supc_v6", "diag_supc_v6.py", "supervision", [], "root",
      ["data10k_geo2/pockets_meta.json", "runs_c_v2/esm_emb.npz", "tmp_chains_tm.m8"],
      ["bench/supervised_c_v6_decomp.json"]),
    T("diag_tm_coverage", "diag_tm_coverage.py", "supervision", [], "root",
      ["data10k_geo2/pockets_meta.json", "runs_c_v2/esm_emb.npz", "tmp_chains_tm.m8"]),
    T("make_figs", "make_figs.py", "figures", [], "root",
      ["STRATIFY_v3.json", "leak_dose_split.json",
       "domain_split/split_v5_graded_split_perq.npz", "domain_split/split_v6_bv6_graded_split_perq.npz",
       "sig/perq/v5_split_mask0.7_perq.npz", "sig/perq/v5_split_mask0.5_perq.npz",
       "domain_split/split_v5_graded_crossunitchainclean_perq.npz",
       "domain_split/split_v6_graded_crossunitchainclean_perq.npz",
       "sig/perq/v5_crossunit_chainclean_mask0.7_perq.npz",
       "sig/perq/v5_crossunit_chainclean_mask0.5_perq.npz",
       "domain_split/split_v5_graded_crossfold_perq.npz", "domain_split/split_v6_graded_crossfold_perq.npz",
       "sig/perq/v5_crossfold_mask0.7_perq.npz", "sig/perq/v5_crossfold_mask0.5_perq.npz"],
      ["figs/fig1_workflow.pdf", "figs/fig2_leakage.pdf", "figs/fig3_external_downstream.pdf"]),
]


def link_path(src: Path, dst: Path, replace: bool = False) -> None:
    """Link a file or directory, falling back to a copy when links are unavailable."""
    if not src.exists():
        return
    if dst.exists() or dst.is_symlink():
        if not replace:
            return
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        dst.symlink_to(src, target_is_directory=src.is_dir())
    except (OSError, NotImplementedError):
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)


def link_tree(src: Path, dst: Path) -> None:
    """Create a real directory and link all files below it recursively."""
    if not src.exists() or not src.is_dir():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.rglob("*"):
        if p.is_file():
            link_path(p, dst / p.relative_to(src))


def prepare_workspace(project: Path) -> Path:
    """Build an isolated project-shaped workspace without modifying the original project."""
    if RUNTIME.exists():
        shutil.rmtree(RUNTIME)
    bench = RUNTIME / "bench"
    bench.mkdir(parents=True, exist_ok=True)
    # Preserve original helper modules, but give packaged scripts priority.
    original_bench = project / "bench"
    if original_bench.is_dir():
        for p in original_bench.glob("*.py"):
            link_path(p, bench / p.name)
    for p in sorted(CODE_DIR.glob("*.py")):
        link_path(p, bench / p.name, replace=True)

    special = {"bench", "domain_split", "sig", "refs", "tm", "pps", ".git", ".workflow_runtime", "supplementary_data", "figs"}
    for p in project.iterdir():
        if p.name in special:
            continue
        link_path(p, RUNTIME / p.name)
    for name in ("domain_split", "sig", "refs", "tm", "pps"):
        link_tree(project / name, RUNTIME / name)
    # Canonical released splits override project copies without altering them.
    for p in (PACKAGE / "SD1_splits").rglob("*"):
        if p.is_file():
            link_path(p, RUNTIME / "domain_split" / p.relative_to(PACKAGE / "SD1_splits"), replace=True)
    seq_hits = os.environ.get("SEQ_HITS")
    if seq_hits:
        link_path(Path(seq_hits), RUNTIME / "all02.tsv", replace=True)
    # Optional path overrides supplied by reproduce_config.json. Only v5 has a
    # single-file alias; v6 uses a separate key to avoid sharing the same perq file.
    cfg_path = os.environ.get("WORKFLOW_CONFIG")
    if cfg_path and Path(cfg_path).exists():
        cfg = json.loads(Path(cfg_path).read_text())
        for key, rel in (("data", "data10k_geo2"), ("splits", "domain_split"),
                         ("hits", "all02.tsv"), ("tm", "tmp_chains_tm.m8"),
                         ("units", "domain_split/pocket_domain_units.json"),
                         ("b", "runs_b_geo2"), ("c", "runs_c_v2"),
                         ("perq", "domain_split/split_v5_graded_split_perq.npz"),
                         ("perq_v6", "domain_split/split_v6_bv6_graded_split_perq.npz")):
            value = cfg.get(key)
            if value:
                src = Path(value).expanduser()
                if src.exists():
                    link_path(src, RUNTIME / rel, replace=True)
                else:
                    print(f"WARNING configured input does not exist: {key}={src}")
    (RUNTIME / "sig" / "perq").mkdir(parents=True, exist_ok=True)
    (RUNTIME / "figs").mkdir(exist_ok=True)
    (RUNTIME / "bench" / "workflow_logs").mkdir(exist_ok=True)
    tm_bin = None
    for candidate in (project / "bench" / "TMalign", project / "TMalign", shutil.which("TMalign")):
        if candidate and Path(candidate).exists():
            tm_bin = Path(candidate)
            break
    if tm_bin:
        link_path(tm_bin, bench / "TMalign", replace=True)
    return RUNTIME


GPU_SCRIPTS = {
    "conditional_rate.py", "v1_exact.py", "s3_partial_placebo.py", "dual_half.py",
    "eval_graded.py", "eval_v3_cross.py", "eval_struct_mask.py", "b_datloss_control.py",
    "b_datloss_control_draws.py", "b_seed_spread.py", "pair_level_rate.py",
    "pair_level_bydrug.py", "pair_level_paired.py", "p1c_closure.py", "esm_ppl_audit.py",
    "ppl_targets.py", "supervised_c.py", "supervised_c_pair.py", "diag_supc_v6.py",
    "diag_tm_coverage.py", "external_eval.py",
}


def is_gpu_task(task: Task) -> bool:
    return task.gpu or task.script in GPU_SCRIPTS


def command_argv(task: Task, command: tuple[str, ...], python: str, workspace: Path) -> list[str]:
    argv = list(command)
    if is_gpu_task(task) and os.environ.get("WORKFLOW_GPU"):
        gpu = os.environ["WORKFLOW_GPU"]
        if "--gpu" in argv:
            argv[argv.index("--gpu") + 1] = gpu
        else:
            argv += ["--gpu", gpu]
    if argv[0] == "{script}":
        return [python, str(workspace / "bench" / task.script), *argv[1:]]
    return argv


def task_cwd(task: Task, workspace: Path) -> Path:
    return workspace / "bench" if task.cwd == "bench" else workspace


def state_path(workspace: Path) -> Path:
    # Keep resume state outside the rebuilt runtime directory.
    return PACKAGE / "workflow_state.json"


def load_state(workspace: Path) -> dict:
    p = state_path(workspace)
    if p.exists():
        try:
            return json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            pass
    return {"tasks": {}}


def save_state(workspace: Path, state: dict) -> None:
    state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())
    state_path(workspace).write_text(json.dumps(state, indent=2, ensure_ascii=False))


def selected_tasks(args) -> list[Task]:
    tasks = list(TASKS)
    if args.stage != "all":
        tasks = [t for t in tasks if t.stage == args.stage]
    if args.only:
        wanted = set(args.only.split(","))
        tasks = [t for t in tasks if t.id in wanted or t.script in wanted]
    if args.skip:
        unwanted = set(args.skip.split(","))
        tasks = [t for t in tasks if t.id not in unwanted and t.script not in unwanted]
    return tasks


def missing_inputs(task: Task, workspace: Path) -> list[str]:
    missing = []
    for rel in task.needs:
        p = workspace / rel
        if not p.exists():
            missing.append(rel)
    for tool in task.tools:
        if tool == "TMalign" and not (workspace / "bench" / "TMalign").exists():
            missing.append("bench/TMalign")
        elif tool == "mmseqs" and not shutil.which("mmseqs"):
            missing.append("mmseqs (executable on PATH)")
    return missing


def check_outputs(task: Task, workspace: Path) -> list[str]:
    return [rel for rel in task.outputs if not (workspace / rel).exists()]


def write_markdown_summary(rows: list[dict]) -> None:
    out = Path(os.environ.get("WORKFLOW_OUT", str(PACKAGE / "reproduce_out")))
    out.mkdir(parents=True, exist_ok=True)
    lines = ["| task | script | stage | status | seconds | log |", "|---|---|---|---:|---|"]
    for row in rows:
        record = row["record"]
        seconds = round(sum(c.get("seconds", 0) for c in record.get("commands", [])), 3)
        lines.append(f"| {record['id']} | {record['script']} | {record['stage']} | {record['status']} | {seconds} | {record.get('log', '')} |")
    (out / "reproduce_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_task(task: Task, workspace: Path, python: str) -> dict:
    record = {"id": task.id, "script": task.script, "stage": task.stage, "commands": []}
    missing = missing_inputs(task, workspace)
    if missing:
        record.update(status="missing", missing=missing)
        return record
    env = os.environ.copy()
    env["PROJECT"] = str(workspace)
    env["PS_ROOT"] = str(workspace)  # compatibility with scripts using the older variable name
    env["DATA_ROOT"] = env.get("DATA_ROOT", str(workspace))
    env["PYTHONPATH"] = os.pathsep.join([
        str(workspace), str(workspace / "domain_split"), str(workspace / "bench"),
        env.get("PYTHONPATH", ""),
    ])
    env["PYTHONUNBUFFERED"] = "1"
    if is_gpu_task(task) and os.environ.get("WORKFLOW_GPU"):
        env["CUDA_VISIBLE_DEVICES"] = os.environ["WORKFLOW_GPU"]
    log_dir = Path(os.environ.get("WORKFLOW_OUT", str(PACKAGE / "reproduce_out"))) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{task.id}.log"
    commands = task.commands or (("{script}", *task.args),)
    for command in commands:
        argv = command_argv(task, command, python, workspace)
        record["commands"].append({"argv": argv, "cwd": str(task_cwd(task, workspace))})
        started = time.time()
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n$ {' '.join(argv)}\n")
            proc = subprocess.Popen(argv, cwd=task_cwd(task, workspace), env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace", bufsize=1)
            assert proc.stdout is not None
            for line in proc.stdout:
                log.write(line)
                log.flush()
            rc = proc.wait()
        record["commands"][-1]["returncode"] = rc
        record["commands"][-1]["seconds"] = round(time.time() - started, 3)
        if rc != 0:
            record.update(status="failed", returncode=rc, log=str(log_path))
            return record
    missing_out = check_outputs(task, workspace)
    if missing_out:
        record.update(status="missing_outputs", missing_outputs=missing_out, log=str(log_path))
        return record
    record.update(status="success", log=str(log_path))
    return record


def syntax_report() -> list[str]:
    errors = []
    for p in sorted(CODE_DIR.glob("*.py")):
        try:
            ast.parse(p.read_text(encoding="utf-8"))
        except (OSError, SyntaxError) as exc:
            errors.append(f"{p.name}: {exc}")
    return errors


def cmd_list(args) -> int:
    scripts = sorted({t.script for t in TASKS})
    print(f"{len(scripts)} analysis scripts; {len(TASKS)} scheduled tasks")
    for t in TASKS:
        print(f"{t.stage:12s} {t.id:28s} {t.script:28s} {'gpu' if is_gpu_task(t) else '-'}")
    return 0


def cmd_check(args) -> int:
    errors = syntax_report()
    if errors:
        print("Syntax errors:")
        for e in errors:
            print("  " + e)
        return 1
    print(f"Syntax: PASS ({len(list(CODE_DIR.glob('*.py')))} scripts)")
    if not args.project:
        print("No original project supplied; input checks were not run. Use --project or set PROJECT.")
        return 0
    project = Path(args.project).expanduser().resolve()
    if not project.is_dir():
        print(f"PROJECT does not exist: {project}")
        return 2
    workspace = prepare_workspace(project)
    failures = []
    for t in selected_tasks(args):
        missing = missing_inputs(t, workspace)
        if missing:
            failures.append((t, missing))
    if failures:
        print("Missing inputs or tools:")
        for t, missing in failures:
            print(f"  {t.id}: {', '.join(missing)}")
        return 1
    print(f"Environment and required inputs: PASS ({project})")
    return 0


def cmd_dry_run(args) -> int:
    python = os.environ.get("PY", "python3")
    for t in selected_tasks(args):
        commands = t.commands or (("{script}", *t.args),)
        for command in commands:
            argv = command_argv(t, command, python, RUNTIME)
            print(f"[{t.id}] (cd {task_cwd(t, RUNTIME)} && {' '.join(argv)})")
    return 0


def cmd_run(args) -> int:
    if not args.project:
        print("A full run requires --project /path/to/original/project (or the PROJECT environment variable).")
        return 2
    project = Path(args.project).expanduser().resolve()
    if not project.is_dir():
        print(f"PROJECT does not exist: {project}")
        return 2
    errors = syntax_report()
    if errors:
        for e in errors:
            print(e)
        return 1
    workspace = prepare_workspace(project)
    state = load_state(workspace)
    records = state.setdefault("tasks", {})
    failures = []
    report_rows = []
    attempted = 0
    skipped = 0
    python = os.environ.get("PY", "python3")
    for task in selected_tasks(args):
        if records.get(task.id, {}).get("status") == "success" and not args.force:
            skipped += 1
            print(f"SKIP {task.id} (previous success)")
            report_rows.append({"record": {"id": task.id, "script": task.script, "stage": task.stage,
                                           "status": "skipped", "commands": [], "log": records[task.id].get("log")}})
            continue
        attempted += 1
        print(f"RUN {task.id} ({task.script})")
        record = run_task(task, workspace, python)
        records[task.id] = record
        report_rows.append({"record": record})
        save_state(workspace, state)
        status = record["status"]
        print(f"  -> {status}")
        if status != "success":
            failures.append(record)
            if not args.keep_going:
                break
    state["summary"] = {"attempted": attempted, "skipped": skipped, "failed": len(failures)}
    save_state(workspace, state)
    write_markdown_summary(report_rows)
    print(json.dumps(state["summary"], ensure_ascii=False))
    if failures:
        print("Incomplete tasks:")
        for record in failures:
            detail = record.get("missing") or record.get("missing_outputs") or record.get("returncode")
            print(f"  {record['id']}: {record['status']} {detail}; log={record.get('log')}")
        return 1
    print("All selected tasks completed successfully.")
    return 0


def add_filters(parser: argparse.ArgumentParser) -> None:
    stages = ["all", "splits", "metrics", "stratify", "controls", "pretraining",
              "significance", "external", "supervision", "figures"]
    parser.add_argument("--stage", choices=stages, default="all")
    parser.add_argument("--only", default="", help="Comma-separated task IDs or script names")
    parser.add_argument("--skip", default="", help="Comma-separated task IDs or script names to skip")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List all scheduled tasks")
    check = sub.add_parser("check", help="Check syntax, environment and required inputs")
    check.add_argument("--project", default=os.environ.get("PROJECT"))
    add_filters(check)
    dry = sub.add_parser("dry-run", help="Print every command without executing it")
    add_filters(dry)
    run = sub.add_parser("run", help="Run all or selected tasks")
    run.add_argument("--project", default=os.environ.get("PROJECT"))
    run.add_argument("--keep-going", action="store_true", help="Continue after failed or missing tasks")
    run.add_argument("--force", action="store_true", help="Rerun tasks marked successful in the state file")
    add_filters(run)
    args = parser.parse_args()
    if args.command == "list":
        return cmd_list(args)
    if args.command == "check":
        return cmd_check(args)
    if args.command == "dry-run":
        return cmd_dry_run(args)
    return cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
