#!/usr/bin/env bash
# Jetson AGX Orin (64 GB, 12 cores): episode-level runs that mirror Thor's T2 and G6.
#
#   bash scripts/run_orin.sh smoke              # one N=1 cell, 2 episodes: EGL, services, memory
#   bash scripts/run_orin.sh o2 [stamp]         # O2: N = 1 2 4 (ORIN_O2_LEVELS), 3 repeats, c8
#   bash scripts/run_orin.sh o3 [stamp]         # O3: N = 4, nobatch vs greedy (max 16), 3 repeats
#
# Layout as on Thor (4 service cores, rest to episodes): services/proxies/sampler on
# cores 0-3, episodes on 4-11 (8 cores; Thor T2 used 10). MPS on, cuDNN off
# (RS_DISABLE_CUDNN=1), GPU sampler tegrastats (RS_GPU_SAMPLER=tegra), both from env/.env
# (env/orin/setup.sh). Episode lists: configs/cpu_scaling.yaml (O2) and configs/g6_batch.yaml
# (O3), the same G5 held-out set as Thor T2 / G6 (results/cpu_scaling/20261201-021557,
# results/g6/20261206-014233). Run inside tmux; both drivers resume a stamp.
# Set ORIN_O2_LEVELS="1 2 4 8" only after the smoke cell shows room for 8 episodes.
set -euo pipefail
cd "$(dirname "$0")/.."
what="${1:?smoke | o2 | o3}"; stamp="${2:-}"

grep -q '^RS_DISABLE_CUDNN=1' env/.env || { echo "env/.env lacks RS_DISABLE_CUDNN=1: run env/orin/setup.sh" >&2; exit 1; }
grep -q '^RS_GPU_SAMPLER=tegra' env/.env || { echo "env/.env lacks RS_GPU_SAMPLER=tegra: run env/orin/setup.sh" >&2; exit 1; }
export MUJOCO_GL="${MUJOCO_GL:-egl}" PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

# refuse to start on a busy or swapping board (the Orin is shared)
free_mb=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
swap_used=$(awk '/SwapTotal/ {t=$2} /SwapFree/ {f=$2} END {print int((t-f)/1024)}' /proc/meminfo)
echo "[orin] MemAvailable ${free_mb} MB, swap used ${swap_used} MB"
(( free_mb >= ${ORIN_MIN_FREE_MB:-40000} )) || { echo "[orin] less than ${ORIN_MIN_FREE_MB:-40000} MB available; not starting" >&2; exit 1; }
others=$(ps -eo user=,pcpu= | awk -v me="$(id -un)" '$1 != me && $2 > 50 {n++} END {print n+0}')
(( others == 0 )) || { echo "[orin] $others processes of other users above 50% CPU; not starting" >&2; ps -eo user,pid,pcpu,rss,comm --sort=-pcpu | head; exit 1; }

case "$what" in
  smoke)
    X2_BUDGETS=8 X2_SERVICE_CORES=4 X2_LEVELS=1 X2_REPEATS=1 X2_WARMUP_LEVEL=1 \
      bash scripts/run_cpu_scaling.sh ${stamp:+"$stamp"} ;;
  o2)
    X2_BUDGETS=8 X2_SERVICE_CORES=4 X2_LEVELS="${ORIN_O2_LEVELS:-1 2 4}" X2_REPEATS=3 X2_WARMUP_LEVEL=4 \
      bash scripts/run_cpu_scaling.sh ${stamp:+"$stamp"} ;;
  o3)
    G6_ARMS="nobatch greedy" G6_LEVELS="${ORIN_O3_LEVELS:-4}" G6_REPEATS=3 \
      bash scripts/run_g6.sh ${stamp:+"$stamp"} ;;
  *) echo "unknown: $what" >&2; exit 2 ;;
esac
