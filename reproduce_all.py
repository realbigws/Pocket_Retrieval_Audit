#!/usr/bin/env python3
"""DSH-compatible front end for the validated run_all.py workflow driver."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SD = HERE / "supplementary_data"
BACKEND = SD / "run_all.py"
CONFIG = HERE / "reproduce_config.json"


def verify_checksums() -> int:
    tsv = SD / "SD13_checksums.tsv"
    bad = checked = 0
    for line in tsv.read_text(encoding="utf-8").splitlines()[1:]:
        if not line.strip():
            continue
        name, size, md5 = line.split("\t")
        p = SD / name
        if not p.is_file():
            print(f"  MISSING {name}")
            bad += 1
            continue
        data = p.read_bytes()
        checked += 1
        if len(data) != int(size) or hashlib.md5(data).hexdigest() != md5:
            print(f"  MISMATCH {name}")
            bad += 1
    print(f"checksums: {checked} checked, {bad} failed")
    return 1 if bad else 0


def load_config(args) -> dict:
    cfg = {}
    if CONFIG.exists():
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    if args.project_root:
        cfg["project_root"] = args.project_root
    if args.out:
        cfg["out"] = args.out
    if args.gpu:
        cfg["gpu"] = args.gpu
    cfg.setdefault("project_root", os.environ.get("PROJECT", ""))
    cfg.setdefault("out", "reproduce_out")
    cfg.setdefault("gpu", "0")
    return cfg


def backend(cfg: dict, command: list[str]) -> int:
    env = os.environ.copy()
    env["WORKFLOW_CONFIG"] = str(CONFIG)
    out = Path(cfg["out"]).expanduser()
    if not out.is_absolute():
        out = HERE / out
    env["WORKFLOW_OUT"] = str(out)
    env["WORKFLOW_GPU"] = str(cfg["gpu"])
    if cfg.get("project_root"):
        env["PROJECT"] = cfg["project_root"]
    return subprocess.call([sys.executable, str(BACKEND), *command], env=env)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--list", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--plan", action="store_true")
    p.add_argument("--run", default=None, metavar="STAGE|all")
    p.add_argument("--project-root", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--gpu", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--fail-fast", action="store_true")
    args = p.parse_args()
    cfg = load_config(args)

    if args.list:
        return backend(cfg, ["list"])
    if args.check:
        rc = verify_checksums()
        return rc if rc else backend(cfg, ["check"])
    if args.plan:
        return backend(cfg, ["check", "--project", cfg["project_root"]] if cfg.get("project_root") else ["check"])
    if not args.run:
        p.print_help()
        return 2

    if args.dry_run:
        command = ["dry-run"]
    else:
        command = ["run", "--project", cfg["project_root"]]
    if args.run != "all":
        command += ["--only", args.run]
    if not args.fail_fast and not args.dry_run:
        command += ["--keep-going"]
    return backend(cfg, command)


if __name__ == "__main__":
    raise SystemExit(main())
