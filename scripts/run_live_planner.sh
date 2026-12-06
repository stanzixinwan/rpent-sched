#!/usr/bin/env bash
# X1 on Thor: the T2 tasks with an LLM planner in the loop instead of Flash replay.
# Same 32-episode G5 held-out list, same CPU layout (4 service + 10 episode CPUs),
# MPS, standard 120W. Live planners do not call Molmo (RPent rejects
# --molmo-endpoint outside Flash), so the GPU models are Pi0.5 and SAM3.
#
#   bash scripts/run_live_planner.sh                 # results/live_planner/<stamp>/
#   bash scripts/run_live_planner.sh <stamp>         # resume (finished cells skipped)
#
# Cells: a cost probe (N=1, 4 episodes), then N=1 and N=4.
# The Thor container has no Claude Code / Codex CLI, so the default is the api
# planner (ANTHROPIC_API_KEY in env/.env). Overrides: LP_PLANNER (api | claude_code | codex), LP_MODEL, LP_BUDGET_USD (per
# episode cap, claude_code only), LP_LEVELS ("1 4"), LP_EPISODES (16 per level),
# LP_SERVICE_CORES (4), LP_EPISODE_CORES (10), LP_SKIP_PREFLIGHT=1,
# LP_BASE_URL (OpenAI-compatible endpoint for openai-chat: models), LP_NO_IMAGES=1
# (text-only planner models).
set -euo pipefail
source "$(dirname "$0")/common.sh"
STAMP="${1:-$(date +%Y%m%d-%H%M%S)}"
ROOT="$RS_ROOT/results/live_planner/$STAMP"
PLANNER="${LP_PLANNER:-api}"
MODEL="${LP_MODEL:-anthropic:claude-sonnet-5-5}"
BUDGET="${LP_BUDGET_USD:-3}"
read -r -a LEVELS <<<"${LP_LEVELS:-1 4}"
EPISODES="${LP_EPISODES:-16}"
SVC="${LP_SERVICE_CORES:-4}"; EPS="${LP_EPISODE_CORES:-10}"
mkdir -p "$ROOT"
bash scripts/record_platform.sh "$ROOT"

CFG="$ROOT/config.yaml"
python - "$CFG" "$PLANNER" "$MODEL" "$BUDGET" "${LP_BASE_URL:-}" "${LP_NO_IMAGES:-0}" <<'PY'
import sys, yaml
out, planner, model, budget, base_url, no_images = sys.argv[1:]
cfg = yaml.safe_load(open("configs/live_planner.yaml"))
r = cfg["rpent"]
r["planner"], r["model"] = planner, model
args = ["--memory-version", "GPT_5.5_xhigh"]
if planner == "claude_code":
    args += ["--claude-code-max-budget-usd", budget]
if base_url:
    args += ["--base-url", base_url]
if no_images == "1":
    args += ["--no-images"]
r["extra_args"] = args
cfg["name"] = f"x1_live_{planner}"
yaml.safe_dump(cfg, open(out, "w"), sort_keys=False)
PY

eval "export $(python -m rsched.cpu_layout --service-cores "$SVC" --episode-cores "$EPS" --shell)"
export RS_PIN=1
ECPUS="$(python -m rsched.cpu_layout --service-cores "$SVC" --episode-cores "$EPS" --episodes-only)"
echo "service CPUs: $SERVICE_CPUS  episode CPUs: $ECPUS" | tee "$ROOT/cpu_layout.txt"

if [[ ! -f "$ROOT/services.txt" ]]; then
  bash scripts/stop_services.sh; bash scripts/mps.sh start; bash scripts/launch_services.sh
  { echo "mps=1 service_cpus=$SERVICE_CPUS planner=$PLANNER model=$MODEL"; bash scripts/mps.sh status || true; } | tee "$ROOT/services.txt"
fi
PF=(); [[ "${LP_SKIP_PREFLIGHT:-0}" == 1 ]] && PF=(--skip-preflight)

if [[ ! -f "$ROOT/probe/N1_r0/manifest.json" ]]; then
  log "cost probe: N=1, 4 episodes"
  python -m rsched.sweep "$CFG" --levels 1 --repeats 1 --episodes 4 --out "$ROOT/probe" --episode-cpus "$ECPUS" "${PF[@]}"
  python analysis/breakdown.py "$ROOT/probe" 2>/dev/null | grep -iE "cost|planner" | head -5 || true
  log "probe done: check the per-episode cost above; Ctrl+C within 60 s to stop before the full levels"
  sleep 60
fi
for level in "${LEVELS[@]}"; do
  if [[ -f "$ROOT/main/N${level}_r0/manifest.json" ]]; then log "skip N=$level (done)"; continue; fi
  log "N=$level, $EPISODES episodes"
  python -m rsched.sweep "$CFG" --levels "$level" --repeats 1 --episodes "$EPISODES" --out "$ROOT/main" \
    --episode-cpus "$ECPUS" "${PF[@]}"
done
bash scripts/stop_services.sh; bash scripts/mps.sh stop || true
log "X1 done: $ROOT"
log "next: python analysis/anatomy.py --set live_N1=$ROOT/main/N1_r0 --set live_N4=$ROOT/main/N4_r0 --out $ROOT/anatomy"
