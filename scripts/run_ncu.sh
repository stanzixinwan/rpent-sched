#!/usr/bin/env bash
# T5: kernel-level profiles of each model with Nsight Systems and Nsight Compute,
# replaying the recorded requests of a model_profile run. Needs GPU performance
# counters (root, or profiling enabled for users): fine in the Thor container.
#
#   bash scripts/run_ncu.sh <model_profile stamp>      # results/ncu/<stamp>/
#
# Per model (vla, sam3, molmo), alone on the GPU, no MPS:
#   nsys  timeline of NCU_NSYS_CALLS (2) calls inside a cudaProfilerStart/Stop range:
#         every kernel and memcpy with its duration (SAM3's copies, launch gaps)
#   ncu   SpeedOfLight + roofline + memory + launch + occupancy sections for a window
#         of kernels inside one call: NCU_SKIP_<svc> launches skipped, NCU_COUNT_<svc>
#         profiled (defaults: vla 0/1500 = vision + first LLM pass; molmo 6000/1500 =
#         decode steps after the prefill; sam3 0/1500)
# Exports: <svc>.nsys-rep, <svc>_kern.csv / _mem.csv (nsys stats), <svc>.ncu-rep,
# <svc>_ncu.csv (raw metrics per kernel). ~1-1.5 h in all.
set -euo pipefail
source "$(dirname "$0")/common.sh"
STAMP="${1:?usage: run_ncu.sh <model_profile stamp>}"
REQ="$RS_ROOT/results/model_profile/$STAMP/record/N4_r0/requests"
[[ -d "$REQ" ]] || die "no recorded requests at $REQ"
OUT="$RS_ROOT/results/ncu/$STAMP"; mkdir -p "$OUT"
PATH="/usr/local/cuda/bin:$PATH"
command -v ncu >/dev/null || die "ncu not found in this environment"
command -v nsys >/dev/null || die "nsys not found in this environment"
bash scripts/stop_services.sh; bash scripts/mps.sh stop >/dev/null 2>&1 || true
bash scripts/record_platform.sh "$OUT"
ncu --version | tail -1 >"$OUT/tools.txt"; nsys --version >>"$OUT/tools.txt"

healthy() { python - "$1" <<'PY'
import json, sys, urllib.request
body = json.dumps({"method": "healthz", "args": [], "kwargs": {}, "session_id": None}).encode()
req = urllib.request.Request(f"http://127.0.0.1:{sys.argv[1]}/call", data=body, headers={"Content-Type": "application/json"})
try:
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=3) as r:
        sys.exit(0 if json.loads(r.read()).get("ok") else 1)
except Exception:
    sys.exit(1)
PY
}

server_cmd() {  # $1 = svc, $2 = port, $3 = log
  local prof=(-m rsched.profiled_server --service "$1" --log "$3" --)
  case $1 in
    vla)   echo python "${prof[@]}" rpent.robots.components.pi05_vla_server --embodiment libero --cuda-device "$CUDA_DEVICE" --transport http --host 127.0.0.1 --port "$2" ;;
    sam3)  echo python "${prof[@]}" rpent.robots.components.sam3_server --cuda-device "$CUDA_DEVICE" --transport http --host 127.0.0.1 --port "$2" ;;
    molmo) echo env PYTHONPATH="$RS_ROOT:$RS_ROOT/third_party/RPent" MOLMO_CHECKPOINT_PATH="$MOLMO_CHECKPOINT_PATH" \
                "${MOLMO_PYTHON:-$RS_ROOT/.venv-molmo/bin/python}" "${prof[@]}" rsched.molmo_server --cuda-device "$CUDA_DEVICE" --transport http --host 127.0.0.1 --port "$2" ;;
  esac
}

run_one() {  # $1 = svc, $2 = tool (nsys|ncu), $3 = port
  local svc=$1 tool=$2 port=$3 wrap=() calls timeout=()
  if [[ $tool == nsys ]]; then
    wrap=(nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop -t cuda,nvtx,osrt
          --cuda-memory-usage=true -f true -o "$OUT/$svc")
    calls="${NCU_NSYS_CALLS:-2}"
  else
    local sk="NCU_SKIP_$svc" ct="NCU_COUNT_$svc"
    local skip="${!sk:-$([[ $svc == molmo ]] && echo 6000 || echo 0)}" count="${!ct:-1500}"
    wrap=(ncu --profile-from-start off --target-processes all -f -o "$OUT/$svc"
          --section SpeedOfLight --section SpeedOfLight_RooflineChart --section MemoryWorkloadAnalysis
          --section LaunchStats --section Occupancy --launch-skip "$skip" --launch-count "$count")
    calls=1
    timeout=(--timeout-s "${NCU_TIMEOUT_S:-14400}")   # one call under ncu takes tens of minutes
  fi
  log "$svc: $tool"
  # shellcheck disable=SC2046
  OMP_NUM_THREADS="${SERVICE_THREADS:-4}" nohup "${wrap[@]}" $(server_cmd "$svc" "$port" "$OUT/${svc}_${tool}_server.jsonl") \
    >"$OUT/${svc}_${tool}.log" 2>&1 &
  local pid=$!
  for _ in $(seq 360); do healthy "$port" && break; kill -0 "$pid" 2>/dev/null || { tail -30 "$OUT/${svc}_${tool}.log"; die "$svc under $tool exited"; }; sleep 5; done
  python -m rsched.bench_models --service "$svc" --url "http://127.0.0.1:$port" --requests "$REQ/$svc" \
    --out "$OUT/${svc}_${tool}_bench" --gpu "$CUDA_DEVICE" --idle-s 1 --warmup 2 --calls 1 \
    --stage-calls 0 --torch-calls 0 --capture-calls "$calls" --batches "${timeout[@]}"
  # the tools write their reports when the profiled process exits
  pkill -INT -f "rsched.profiled_server --service $svc" || true
  for _ in $(seq 600); do kill -0 "$pid" 2>/dev/null || break; sleep 2; done
  if kill -0 "$pid" 2>/dev/null; then kill "$pid"; sleep 5; fi
  return 0   # a false test as the last command would end the script under set -e
}

port=9200
for svc in ${NCU_SERVICES:-vla sam3 molmo}; do
  [[ -f "$OUT/$svc.nsys-rep" ]] || run_one "$svc" nsys "$port"
  [[ -f "$OUT/$svc.nsys-rep" ]] || log "$svc: no nsys report (see ${svc}_nsys.log)"
  [[ -f "$OUT/$svc.nsys-rep" ]] && nsys stats --force-export=true --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum \
      --format csv --output "$OUT/${svc}" "$OUT/$svc.nsys-rep" >/dev/null 2>&1 || log "$svc: nsys stats failed"
  [[ -f "$OUT/$svc.ncu-rep" ]] || run_one "$svc" ncu "$port"
  [[ -f "$OUT/$svc.ncu-rep" ]] && ncu --import "$OUT/$svc.ncu-rep" --csv --page raw >"$OUT/${svc}_ncu.csv" 2>/dev/null \
      || log "$svc: ncu export failed"
  port=$(( port + 1 ))
done
ls -la "$OUT"
log "T5 done: $OUT"
