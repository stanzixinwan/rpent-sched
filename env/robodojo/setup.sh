#!/usr/bin/env bash
# RoboDojo trial on a rented RTX pod (L40S / RTX 6000 Ada, 48 GB; NOT A100/H100:
# Isaac Sim 5.1 needs RT cores). Follows third_party/RPent/docs/.../robodojo.rst.
# Rerunnable: each step skips if done. Separate venv; does not touch the LIBERO setup.
#
#   cd /workspace && git clone --recursive <repo> rpent-sched && cd rpent-sched
#   bash env/robodojo/setup.sh 2>&1 | tee robodojo_setup.log
#
# Needs: HF_TOKEN (SAM3 is gated). Disk: ~60 GB free (Isaac ~4.5 GB wheels, Pi0.5 7 GB x2, assets).
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$PWD"; RP="$ROOT/third_party/RPent"
DATA="${RD_DATA:-/workspace/robodojo_data}"; mkdir -p "$DATA"
VENV="$ROOT/.venv-robodojo"
step() { printf '\n\033[1;34m[robodojo] %s\033[0m\n' "$*"; }
unset HF_HUB_ENABLE_HF_TRANSFER; export PATH="$HOME/.local/bin:$PATH"

step "0/7 GPU check (must have RT cores)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvidia-smi --query-gpu=name --format=csv,noheader | grep -Eqi 'A100|H100|H200|H20|V100' \
  && { echo "This GPU has no RT cores; Isaac Sim will not run. Rent L40S / RTX 6000 Ada / 4090."; exit 1; }

step "1/7 system packages, uv"
apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
  tmux git git-lfs build-essential libgl1 libegl1 libglib2.0-0 libvulkan1 libxt6 libglu1-mesa >/dev/null
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

step "2/7 venv (Python 3.11) + rpent[robodojo]"
[[ -d "$VENV" ]] || uv venv --python 3.11 "$VENV"
source "$VENV/bin/activate"
cd "$RP"
TB=""; nvidia-smi --query-gpu=name --format=csv,noheader | grep -Eqi 'RTX PRO|5090|Blackwell|B200|B300' && TB="--torch-backend=cu128"
uv pip install -e ".[robodojo]" --extra-index-url https://pypi.nvidia.com \
  --override requirements/robodojo-override.txt $TB
cd "$ROOT"

step "3/7 IsaacLab editable fix (wheel misses config/extension.toml)"
if ! python -c "import isaaclab" 2>/dev/null || [[ ! -d "$DATA/IsaacLab" ]]; then
  [[ -d "$DATA/IsaacLab" ]] || git clone https://github.com/yuechen0614/IsaacLab.git "$DATA/IsaacLab"
  REV=$(uv pip show isaaclab 2>/dev/null | awk '/^Version/{print $2}')
  echo "installed isaaclab version: ${REV:-unknown}; check the runtime's pinned revision (doc says afca7b09)"
  (cd "$DATA/IsaacLab" && git checkout afca7b09 2>/dev/null || true)
  uv pip install --no-deps -e "$DATA/IsaacLab/source/isaaclab" \
    -e "$DATA/IsaacLab/source/isaaclab_assets" -e "$DATA/IsaacLab/source/isaaclab_tasks"
fi

step "4/7 RoboDojo assets + Pi0.5 checkpoint"
hf download RoboDojo-Benchmark/RoboDojo --repo-type dataset --include 'Assets/**' --local-dir "$DATA"
hf download RoboDojo-Benchmark/RoboDojo --repo-type dataset --include 'ckpt/RoboDojo/Pi_05/**' --local-dir "$DATA"
find "$DATA/Assets" -size -200c -name '*.usd*' | head -3   # LFS pointers would show here

step "5/7 convert Pi0.5 JAX -> PyTorch"
ln -sfn "$DATA/ckpt/RoboDojo/Pi_05/RoboDojo-sim-arx_x5-joint-0" "$DATA/pi05_robodojo_arx_x5"
if [[ ! -d "$DATA/pi05_robodojo_arx_x5_torch" ]]; then
  python -m rlinf.utils.ckpt_convertor.convert_openpi_jax_to_python \
    --checkpoint-dir "$DATA/pi05_robodojo_arx_x5/59999" --config-name pi05_aloha \
    --output-path "$DATA/pi05_robodojo_arx_x5_torch"
  echo "!! copy the release's normalization stats next to the converted weights (see doc)"
fi

step "6/7 SAM3 checkpoint"
mkdir -p "$DATA/sam3"
[[ -f "$DATA/sam3/sam3.pt" ]] || hf download facebook/sam3 sam3.pt --local-dir "$DATA/sam3"

step "7/7 env file"
cat > "$ROOT/env/robodojo/env.sh" <<ENV
source $VENV/bin/activate
unset HF_HUB_ENABLE_HF_TRANSFER
export ROBODOJO_ASSETS_ROOT=$DATA
export PI05_CHECKPOINT_PATH=$DATA/pi05_robodojo_arx_x5_torch
export SAM3_CHECKPOINT_PATH=$DATA/sam3/sam3.pt
export ROBODOJO_PLACEMENT_SETTLE_STEPS=1000
export OMNI_KIT_ACCEPT_EULA=YES
# NVIDIA 5.0 USD asset pack (manual, see doc): export ROBODOJO_USD_ASSET_PREFIX=/data/nvidia
ENV
echo "done. next: source env/robodojo/env.sh && bash env/robodojo/smoke.sh"
