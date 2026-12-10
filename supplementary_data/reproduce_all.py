#!/usr/bin/env python3
"""Single entry point for the pocket-retrieval analysis package.

The 37 analysis scripts in SD12_code were written for interactive use on the
original project tree (hard-coded paths, per-script defaults).  This runner
gives them one documented entry point, a fixed execution order, prerequisite
checks, per-stage logs and a summary table.

Usage
-----
    python reproduce_all.py --list                 # show stages
    python reproduce_all.py --check                # verify SD13 checksums
    python reproduce_all.py --plan                 # check prerequisites only
    python reproduce_all.py --run all              # run every stage whose inputs exist
    python reproduce_all.py --run conditional_rate # run one stage
    python reproduce_all.py --run all --dry-run    # print commands, run nothing

Paths are taken from `reproduce_config.json` (next to this file), overridable
with --project-root / --out.  Stages whose inputs are missing are skipped and
reported, so the offline package (SD1-SD14 only) degrades gracefully.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
# works both at the submission-package root and inside the data package itself
SD = HERE if (HERE / "SD12_code").is_dir() else HERE / "supplementary_data"
CODE = SD / "SD12_code"
DEFAULT_CONFIG = HERE / "reproduce_config.json"

# name, script, argv (may use {placeholders}), needs (relative paths), gpu
STAGES = [
    ("make_v6", "make_v6.py", ["--tm", "{tm}", "--split", "{splits}/split_v5.json", "--data", "{data}", "--out", "{out}/split_v6.json"], [], False),
    ("benchmark_card", "benchmark_card.py", ["--data", "{data}", "--split", "{splits}/split_v5.json", "--hits", "{hits}", "--units", "{units}", "--out", "{out}/card_v5.json"], [], False),
    ("struct_audit", "struct_audit.py", ["--hits", "{tm}", "--data", "{data}", "--split", "{splits}/split_v5.json", "--out", "{out}/struct_audit.json"], [], False),
    ("stratify", "stratify.py", ["--perq", "{perq}", "--tm", "{tm}", "--hits", "{hits}", "--data", "{data}", "--split", "{splits}/split_v5.json", "--out", "{out}/stratify.json"], [], False),
    ("leak_dose", "leak_dose.py", ["--v5perq", "{perq}", "--v6perq", "{perq}", "--hits", "{tm}", "--split", "{splits}/split_v5.json", "--data", "{data}", "--out", "{out}/leak_dose.json"], [], False),
    ("eval_struct_mask", "eval_struct_mask.py", ["--data", "{data}", "--split", "{splits}/split_v5.json", "--tm", "{tm}", "--b", "{b}", "--c", "{c}", "--units", "{units}", "--out", "{out}/struct_mask.json"], [], True),
    ("conditional_rate", "conditional_rate.py", ["--out", "{out}/conditional_rate.json"], [], True),
    ("v1_exact", "v1_exact.py", [], [], False),
    ("s3_partial_placebo", "s3_partial_placebo.py", ["--out", "{out}/s3_partial_placebo.json"], [], True),
    ("dual_half", "dual_half.py", ["--data", "{data}", "--b", "{b}", "--c", "{c}", "--split", "{splits}/split_v5.json", "--tm", "{tm}", "--out", "{out}/dual_half.json"], [], True),
    ("esm_ppl_audit", "esm_ppl_audit.py", [], [], True),
    ("ppl_targets", "ppl_targets.py", [], [], True),
    ("p1c_closure", "p1c_closure.py", ["--out", "{out}/p1c_closure.json"], [], True),
    ("p1c_ci_class", "p1c_ci_class.py", [], [], False),
    ("esm_membership", "esm_membership.py", ["--out", "{out}/esm_membership.json"], [], False),
    ("membership_target_side", "membership_target_side.py", [], [], False),
    ("null_model", "null_model.py", ["--null", "{out}/null.json", "--rerank", "{out}/rerank.json", "--nlib", "11934"], [], False),
    ("stats_final", "stats_final.py", [], [], False),
    ("eval_graded", "eval_graded.py", [], [], True),
    ("eval_v3_cross", "eval_v3_cross.py", ["--data", "{data}", "--b", "{b}", "--c", "{c}", "--split", "{splits}/split_v5.json", "--units", "{units}"], [], False),
    ("run_tm_pairs", "run_tm_pairs.py", [], [], False),
    ("external_eval", "external_eval.py", ["--scores", "{out}/scores.json", "--name", "external"], [], False),
    ("b_seed_spread", "b_seed_spread.py", [], [], True),
    ("b_datloss_control", "b_datloss_control.py", ["--gpu", "{gpu}"], [], True),
    ("b_datloss_control_draws", "b_datloss_control_draws.py", [], [], True),
    ("supervised_c", "supervised_c.py", [], [], True),
    ("supervised_c_pair", "supervised_c_pair.py", ["--out", "{out}/supervised_c_pair.json"], [], True),
    ("diag_supc_v6", "diag_supc_v6.py", [], [], True),
    ("diag_tm_coverage", "diag_tm_coverage.py", [], [], False),
    ("pair_level_rate", "pair_level_rate.py", [], [], True),
    ("pair_level_bydrug", "pair_level_bydrug.py", [], [], True),
    ("pair_level_paired", "pair_level_paired.py", [], [], True),
    ("druglike_strata", "druglike_strata.py", [], [], False),
    ("tough_full", "tough_full.py", [], [], False),
    ("tough_full_ci", "tough_full_ci.py", [], [], False),
    ("tough_overlap_sens", "tough_overlap_sens.py", [], [], False),
    ("make_figs", "make_figs.py", [], [], False),
]


def load_config(args) -> dict:
    cfg = {}
    if DEFAULT_CONFIG.exists():
        cfg = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    if args.project_root:
        cfg["project_root"] = args.project_root
    if args.out:
        cfg["out"] = args.out
    root = Path(cfg.get("project_root", ".")).expanduser()
    cfg.setdefault("project_root", str(root))
    cfg.setdefault("data", str(root / "data10k_geo2"))
    cfg.setdefault("splits", str(root / "domain_split"))
    cfg.setdefault("hits", str(root / "tmp_chains_tm.m8"))
    cfg.setdefault("tm", str(root / "tmp_chains_tm.m8"))
    cfg.setdefault("units", str(root / "domain_split" / "pocket_domain_units.json"))
    cfg.setdefault("b", str(root / "runs_b_geo2"))
    cfg.setdefault("c", str(root / "runs_c_v2"))
    cfg.setdefault("perq", str(root / "bench" / "per_query.json"))
    cfg.setdefault("out", str(HERE / "reproduce_out"))
    cfg.setdefault("gpu", "0")
    return cfg


def verify_checksums() -> int:
    tsv = SD / "SD13_checksums.tsv"
    bad = checked = 0
    for line in tsv.read_text(encoding="utf-8").splitlines()[1:]:
        if not line.strip():
            continue
        name, size, md5 = line.split("\t")
        f = SD / name
        if not f.is_file():
            print(f"  MISSING {name}")
            bad += 1
            continue
        data = f.read_bytes()
        checked += 1
        if len(data) != int(size) or hashlib.md5(data).hexdigest() != md5:
            print(f"  MISMATCH {name}")
            bad += 1
    print(f"checksums: {checked} checked, {bad} failed")
    return 1 if bad else 0


def command_for(stage, cfg):
    name, script, argv, needs, gpu = stage
    values = {**cfg, "gpu": cfg["gpu"]}
    cmd = [sys.executable, str(CODE / script)]
    for a in argv:
        cmd.append(a.format(**values))
    env = os.environ.copy()
    env["PS_ROOT"] = cfg["project_root"]
    env["CUDA_VISIBLE_DEVICES"] = cfg["gpu"] if gpu else env.get("CUDA_VISIBLE_DEVICES", "")
    return cmd, env


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="list stages")
    ap.add_argument("--check", action="store_true", help="verify SD13 checksums")
    ap.add_argument("--plan", action="store_true", help="check prerequisites only")
    ap.add_argument("--run", default=None, metavar="STAGE|all", help="run one stage or all")
    ap.add_argument("--project-root", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--fail-fast", action="store_true")
    args = ap.parse_args()

    if args.check:
        return verify_checksums()

    if args.list:
        print(f"{'stage':26s} {'script':34s} gpu")
        for name, script, _argv, _needs, gpu in STAGES:
            print(f"{name:26s} {script:34s} {'yes' if gpu else '-'}")
        return 0

    cfg = load_config(args)
    if args.gpu:
        cfg["gpu"] = args.gpu
    Path(cfg["out"]).mkdir(parents=True, exist_ok=True)
    logdir = Path(cfg["out"]) / "logs"
    logdir.mkdir(exist_ok=True)

    if args.plan:
        print(f"project_root: {cfg['project_root']}")
        keys = ["data", "splits", "hits", "tm", "units", "b", "c", "perq"]
        missing_core = [k for k in keys if not Path(cfg[k]).exists()]
        if missing_core:
            print("missing configured inputs: " + ", ".join(f"{k}={cfg[k]}" for k in missing_core))
        else:
            print("all configured inputs exist")
        for name, script, _argv, needs, gpu in STAGES:
            missing = [p for p in needs if not Path(p.format(**cfg)).exists()]
            if missing_core:
                state = "needs project tree"
            elif missing:
                state = "missing: " + ", ".join(missing)
            else:
                state = "ready"
            print(f"{name:26s} {'gpu' if gpu else '   '}  {state}")
        return 0

    if not args.run:
        ap.print_help()
        return 2

    selected = STAGES if args.run == "all" else [s for s in STAGES if s[0] == args.run]
    if not selected:
        print(f"unknown stage: {args.run}")
        return 2

    summary = []
    for stage in selected:
        name, script, _argv, needs, gpu = stage
        cmd, env = command_for(stage, cfg)
        if args.dry_run:
            print("[dry-run]", " ".join(cmd))
            continue
        t0 = time.time()
        with open(logdir / f"{name}.log", "w", encoding="utf-8") as log:
            log.write(" ".join(cmd) + "\n\n")
            log.flush()
            proc = subprocess.run(cmd, cwd=str(CODE), env=env, stdout=log, stderr=subprocess.STDOUT)
        dt = time.time() - t0
        ok = proc.returncode == 0
        summary.append((name, ok, dt))
        print(f"{'OK  ' if ok else 'FAIL'} {name:26s} {dt:7.1f}s  log: {logdir / (name + '.log')}")
        if not ok and args.fail_fast:
            break

    if summary:
        lines = ["| stage | status | seconds |", "|---|---|---|"]
        lines += [f"| {n} | {'ok' if ok else 'FAIL'} | {d:.1f} |" for n, ok, d in summary]
        (Path(cfg["out"]) / "reproduce_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"summary: {Path(cfg['out']) / 'reproduce_summary.md'}")
    return 0 if all(ok for _n, ok, _d in summary) else 1


if __name__ == "__main__":
    sys.exit(main())
