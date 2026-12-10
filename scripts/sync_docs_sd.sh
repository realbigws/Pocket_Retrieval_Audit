#!/bin/bash
# 把仓库内的 supplementary_data（权威副本）同步到 docs 镜像，并自检。
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SRC="$ROOT/supplementary_data/"
DST="${SD_MIRROR:-/ssdcache/kimi-local/wangsheng-docs/supplementary_data}/"
[ -d "$SRC" ] || { echo "missing $SRC" >&2; exit 2; }
mkdir -p "$DST"
rsync -a --delete --exclude __pycache__ "$SRC" "$DST"
python3 "$ROOT/scripts/check_sd_mirror.py"
echo "[ok] synced $(find "$SRC" -type f -not -path '*__pycache__*' | wc -l) files -> $DST"
