#!/usr/bin/env bash
# Step 3 of the trial: one bounded dev episode (LLM planner, 1 turn), per the doc.
# Needs a planner key (e.g. OPENAI_API_KEY for codex). Pass: env/sam3/vla logs + videos.
set -euo pipefail
cd "$(dirname "$0")/../.."
source env/robodojo/env.sh
python -c "import robodojo_runtime; print(robodojo_runtime.source_root())"
python -c "from robots.robodojo.tasks import list_tasks; import robodojo_runtime as r; print(list_tasks(r.source_root()))" || true
OUT=results/robodojo/smoke_$(date +%m%d_%H%M); mkdir -p "$OUT"
nvidia-smi > "$OUT/platform.txt"
cd third_party/RPent
rpent --robot robodojo --task put_bottles_into_dustbin --layout 0 \
  --planner "${PLANNER:-codex}" --model "${PLANNER_MODEL:?set PLANNER_MODEL}" --max-turns 1 \
  --output-dir "$OLDPWD/$OUT" 2>&1 | tee "$OLDPWD/$OUT/smoke.log"
