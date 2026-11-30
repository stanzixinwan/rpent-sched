#!/usr/bin/env bash
# T4 (Jetson): one power mode, measured the same way for every mode.
# The mode itself is set on the HOST before this runs (nvpmodel needs host sudo):
#
#   host:      sudo nvpmodel -m <id>; sudo nvpmodel -q          # e.g. ids from `sudo nvpmodel -p --verbose`
#   container: bash scripts/run_power_mode.sh <label> <T1 stamp>  # label e.g. 120W, MAXN, 70W
#
# Per mode, into results/power/<label>/:
#   model_profile/  single-model timing + energy (no stage hooks, no torch.profiler),
#                   Pi0.5 at batch 1 and 8, replaying T1's recorded requests
#   cpu_scaling/    8 real episodes at N=1 and 16 at N=4 (MPS, the T2 layout)
# The tegrastats sampler (RS_GPU_SAMPLER=tegra) records GPU clock and power rails,
# so each run shows the clocks the mode actually allowed. ~1.5 h per mode at 120W.
set -euo pipefail
source "$(dirname "$0")/common.sh"
LABEL="${1:?usage: run_power_mode.sh <label> <T1 model_profile stamp>}"
T1="${2:?give the T1 stamp, e.g. 20261123-142449}"
OUT="$RS_ROOT/results/power/$LABEL"
mkdir -p "$OUT"
[[ "${RS_GPU_SAMPLER:-}" == tegra ]] || die "RS_GPU_SAMPLER=tegra expected (Jetson)"
T1REC="$RS_ROOT/results/model_profile/$T1/record"
[[ -f "$T1REC/N4_r0/manifest.json" ]] || die "no T1 recording at $T1REC"

# the mode as the host set it, read back from sysfs (nvpmodel is not in the container)
{ date -Is; echo "label: $LABEL"
  # every core (no `| head`: with pipefail a closed pipe would end the script here)
  for f in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_max_freq; do echo "$f $(cat "$f")"; done
  for f in /sys/class/devfreq/gpu-gpc-0/{min_freq,max_freq,governor}; do echo "$f $(cat "$f" 2>/dev/null)"; done
  echo "online CPUs: $(cat /sys/devices/system/cpu/online)"; } | tee "$OUT/mode.txt"

# 1. single models: reuse T1's recording (run_model_profile.sh skips recording when it exists)
MP="$RS_ROOT/results/model_profile/power-$LABEL"
mkdir -p "$MP"; [[ -e "$MP/record" ]] || ln -s "$T1REC" "$MP/record"
MP_CALLS="${PM_CALLS:-50}" MP_BATCHES="1 8" MP_BENCH_ARGS="--stage-calls 0 --torch-calls 0" \
  bash scripts/run_model_profile.sh "power-$LABEL"
ln -sfn "$MP" "$OUT/model_profile"

# 2. episodes at N=1 and N=4 (T2 layout and config)
CS_STAMP="power-$LABEL"
X2_SERVICE_CORES="${RS_SERVICE_CORES:-4}" X2_BUDGETS="${RS_EPISODE_CORES:-10}" X2_LEVELS="1 4" X2_REPEATS=1 \
  bash scripts/run_cpu_scaling.sh "$CS_STAMP"
CS="$RS_ROOT/results/cpu_scaling/$CS_STAMP"
find "$CS" -type d -name episodes -prune -exec rm -rf {} +   # not analysed; the shared disk is small
ln -sfn "$CS" "$OUT/cpu_scaling"
bash scripts/stop_services.sh; bash scripts/mps.sh stop || true
log "T4 $LABEL done: $OUT (set the next mode on the host, then rerun with another label)"
