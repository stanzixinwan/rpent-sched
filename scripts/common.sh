# Sourced by the other scripts: repo root, venv, and env/.env.
RS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export RS_ROOT
cd "$RS_ROOT"

if [[ -f "$RS_ROOT/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$RS_ROOT/.venv/bin/activate"
fi

if [[ -f "$RS_ROOT/env/.env" ]]; then
  # variables already set in the environment win over env/.env, so a one-off
  # override works: RS_EPISODE_CORES=8 bash scripts/...
  _rs_keep="$(export -p)"
  set -a
  # shellcheck disable=SC1091
  source "$RS_ROOT/env/.env"
  set +a
  eval "$_rs_keep"
  unset _rs_keep
fi

# Debug switches that change what is measured: refuse to run with them set.
# (CUDA_LAUNCH_BLOCKING=1 left in a shell after debugging made every launch
# synchronous and inflated Jetson model times 2-3x; see docs.)
for _v in CUDA_LAUNCH_BLOCKING TORCH_USE_CUDA_DSA; do
  if [[ -n "${!_v:-}" && "${!_v}" != 0 && "${RS_ALLOW_DEBUG_ENV:-0}" != 1 ]]; then
    echo "[rsched] $_v=${!_v} is set: it changes the timings. unset $_v (or RS_ALLOW_DEBUG_ENV=1 for debugging)" >&2
    exit 1
  fi
done
unset _v

# RS_PIN=1 (env/.env): one CPU layout for every experiment on this machine.
# Model servers, proxies and the GPU sampler get RS_SERVICE_CORES CPUs (default 8),
# episodes and their simulators RS_EPISODE_CORES (default 24); see rsched/cpu_layout.py.
if [[ "${RS_PIN:-0}" == 1 && -z "${RS_EPISODE_CPUS:-}" ]]; then
  _layout="$(cd "$RS_ROOT" && python -m rsched.cpu_layout --service-cores "${RS_SERVICE_CORES:-8}" \
    --episode-cores "${RS_EPISODE_CORES:-24}" --shell)" || { echo "[rsched] CPU layout failed" >&2; exit 1; }
  eval "export $_layout"
  unset _layout
fi

: "${VLA_PORT:=9000}"
: "${SAM3_PORT:=9001}"
: "${MOLMO_PORT:=9002}"
: "${CUDA_DEVICE:=0}"
: "${LIBERO_TYPE:=pro}"
export VLA_PORT SAM3_PORT MOLMO_PORT CUDA_DEVICE LIBERO_TYPE

SERVICE_DIR="$RS_ROOT/results/services"
mkdir -p "$SERVICE_DIR"

log() { printf '\033[1;34m[rsched]\033[0m %s\n' "$*"; }
die() { printf '\033[1;31m[rsched] %s\033[0m\n' "$*" >&2; exit 1; }
