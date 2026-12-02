#!/usr/bin/env bash
# X14: SAM3 top-1 selection on the GPU (rsched/sam3_top1_server.py) vs the stock server.
# The stock server copies all 200 candidate masks (839 MB float32) to the host and
# keeps one; the fix copies only the chosen mask. Same recording, same episodes.
#
#   bash scripts/run_sam3_top1.sh <T1 model_profile stamp>      # results/sam3_top1/
#
# 1. check   replay every recorded SAM3 request with RS_SAM3_TOP1_CHECK=1: the fix and
#            the stock selection run side by side and any difference aborts the run
# 2. single  SAM3 alone, MP_CALLS (100) calls, arms in the order stock, top1, top1, stock
# 3. episodes N=1 (8) and N=4 (16), MPS, T2 layout, same episode list for every arm,
#            order stock, top1, top1, stock (pairs by position: r0 = runs 1-2, r1 = runs 3-4)
# Overrides: S14_CALLS (100), S14_LEVELS ("1 4"), S14_SKIP_EPISODES=1. ~2 h on Thor.
set -euo pipefail
source "$(dirname "$0")/common.sh"
T1="${1:?usage: run_sam3_top1.sh <T1 model_profile stamp>}"
T1REC="$RS_ROOT/results/model_profile/$T1/record"
[[ -f "$T1REC/N4_r0/manifest.json" ]] || die "no T1 recording at $T1REC"
OUT="$RS_ROOT/results/sam3_top1"; mkdir -p "$OUT"
STOCK=rpent.robots.components.sam3_server
FIX=rsched.sam3_top1_server
module_of() { [[ $1 == top1 ]] && echo "$FIX" || echo "$STOCK"; }

single() {  # $1 = label, $2 = module, extra env before the call
  local st="sam3top1-$1" mp="$RS_ROOT/results/model_profile/sam3top1-$1"
  mkdir -p "$mp"; [[ -e "$mp/record" ]] || ln -s "$T1REC" "$mp/record"
  SAM3_MODULE="$2" MP_SERVICES=sam3 MP_CALLS="${S14_CALLS:-100}" bash scripts/run_model_profile.sh "$st"
  ln -sfn "$mp" "$OUT/single_$1"
}

# 1. equivalence on every recorded request
RS_SAM3_TOP1_CHECK=1 single check "$FIX"
log "check passed: the GPU top-1 selection returned the stock result on every call"

# 2. single model, ABBA
i=0; for arm in stock top1 top1 stock; do i=$((i + 1)); single "${arm}_$i" "$(module_of "$arm")"; done

# 3. episodes, ABBA
if [[ "${S14_SKIP_EPISODES:-0}" != 1 ]]; then
  bash scripts/stop_services.sh   # run_model_profile.sh leaves its last profiled server running
  i=0
  for arm in stock top1 top1 stock; do
    i=$((i + 1)); st="sam3top1-${arm}_$i"
    [[ -L "$OUT/episodes_${arm}_$i" ]] && { log "skip $st (done)"; continue; }
    SAM3_MODULE="$(module_of "$arm")" X2_SERVICE_CORES="${RS_SERVICE_CORES:-4}" X2_BUDGETS="${RS_EPISODE_CORES:-10}" \
      X2_LEVELS="${S14_LEVELS:-1 4}" X2_REPEATS=1 bash scripts/run_cpu_scaling.sh "$st"
    cs="$RS_ROOT/results/cpu_scaling/$st"
    find "$cs" -type d -name episodes -prune -exec rm -rf {} +   # the shared disk is small
    ln -sfn "$cs" "$OUT/episodes_${arm}_$i"
  done
fi
bash scripts/stop_services.sh; bash scripts/mps.sh stop || true
log "X14 done: $OUT"
