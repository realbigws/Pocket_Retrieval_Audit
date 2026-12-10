#!/bin/bash
# Reproduce the Supplementary Data from the project tree.
# Assumes PROJECT points at .../ps2_surpass_20261104/pocket_search.
set -euo pipefail
PROJECT=${PROJECT:-/ssdcache/kimi-local/dev/ps2_runs/ps2_surpass_20261104/pocket_search}
PY=${PY:-/ssdcache/kimi-local/bioagent-main/tool/protenix/envs/protenix/bin/python}

# 1. splits and cards
$PY "$PROJECT/bench/make_v6.py" --split "$PROJECT/domain_split/split_v5.json" \
    --tm "$PROJECT/tmp_chains_tm.m8"
$PY "$PROJECT/bench/benchmark_card.py" --split "$PROJECT/domain_split/split_v6.json" \
    --struct-hits "$PROJECT/tmp_chains_tm.m8"

# 2. per-query metrics (GPU 1)
CUDA_VISIBLE_DEVICES=1 $PY "$PROJECT/domain_split/eval_graded.py" \
    --data "$PROJECT/data10k_geo2" --b "$PROJECT/runs_b_geo2" --c "$PROJECT/runs_c_v2" \
    --split "$PROJECT/domain_split/split_v5.json" --modes split --gpu 0
CUDA_VISIBLE_DEVICES=1 $PY "$PROJECT/domain_split/eval_graded.py" \
    --data "$PROJECT/data10k_geo2" --b "$PROJECT/runs_b_geo2v6" --c "$PROJECT/runs_c_v2" \
    --split "$PROJECT/domain_split/split_v6.json" --modes split --gpu 0

# 3. conditional rates, transitions, partial placebo, dual-half
CUDA_VISIBLE_DEVICES=1 $PY "$PROJECT/bench/conditional_rate.py" --gpu 1
CUDA_VISIBLE_DEVICES=1 $PY "$PROJECT/bench/v1_exact.py"
CUDA_VISIBLE_DEVICES=1 $PY "$PROJECT/bench/s3_partial_placebo.py" --gpu 1
CUDA_VISIBLE_DEVICES=1 $PY "$PROJECT/bench/dual_half.py" --gpu 1

# 4. pseudo-perplexity and statistics
CUDA_VISIBLE_DEVICES=1 $PY "$PROJECT/bench/esm_ppl_audit.py" ppl --gpu 1 --query-only --lib-sample 2000
$PY "$PROJECT/sig/stats_final.py"

# 5. rebuild this package (tables + checksums)
$PY "$PROJECT/bench/build_supplementary.py"
