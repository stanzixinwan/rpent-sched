#!/usr/bin/env bash
# Jetson AGX Orin, no sudo, no Docker: plain venvs on /data. Run after torch is installed
# in .venv (cu130 wheel, sm_87). ORIN_EPISODES=1 also fetches the LIBERO-PRO assets and
# checks MuJoCo EGL rendering, for episode runs (scripts/run_orin.sh).
#   bash env/orin/setup.sh
# Checkpoints: copied from Thor if ORIN_CKPT_FROM is set (rsync source), else downloaded.
# cuDNN is disabled as on Thor (RS_DISABLE_CUDNN=1) so the two Jetsons run the same kernels.
set -euo pipefail
cd "$(dirname "$0")/../.."
log() { printf '\033[1;34m[orin-setup] %s\033[0m\n' "$*"; }
[[ -d .venv ]] || { echo "create .venv and install torch first" >&2; exit 1; }
.venv/bin/python -c "import torch; assert torch.cuda.is_available(); assert any(a.startswith('sm_8') for a in torch.cuda.get_arch_list()), torch.cuda.get_arch_list(); print('torch', torch.__version__)"
TORCH_VER=$(.venv/bin/python -c "import torch,re; print(re.sub(r'\+.*','',torch.__version__))")
TV_VER=$(.venv/bin/python -c "import torchvision,re; print(re.sub(r'\+.*','',torchvision.__version__))")
IDX=https://download.pytorch.org/whl/cu130

# keep torch pinned to the installed build
printf 'torch==%s\ntorchvision==%s\n' "$TORCH_VER" "$TV_VER" > .orin-constraints.txt
# openpi pulls jax[cuda12] (x86-style CUDA 12 wheels from pypi.nvidia.com); the PyTorch
# Pi0.5 path does not use JAX on the GPU, so take plain CPU jax
echo 'jax==0.5.3' >> .orin-constraints.txt
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-600}

log "rsched + RPent into .venv"
uv pip install --python .venv/bin/python --extra-index-url "$IDX" --index-strategy unsafe-best-match \
  --overrides .orin-constraints.txt -e ".[test,gpu]" "huggingface_hub>=0.34,<1.0" modelscope nvidia-ml-py
uv pip install --python .venv/bin/python --extra-index-url "$IDX" --index-strategy unsafe-best-match \
  --overrides .orin-constraints.txt -e "third_party/RPent[libero-pro]"

if [[ ! -d .venv-molmo ]]; then log "creating .venv-molmo"; uv venv --python 3.12 .venv-molmo; fi
uv pip install --python .venv-molmo/bin/python --index-url "$IDX" "torch==$TORCH_VER" "torchvision==$TV_VER"
uv pip install --python .venv-molmo/bin/python --extra-index-url "$IDX" --index-strategy unsafe-best-match \
  --overrides .orin-constraints.txt -e "third_party/RPent[molmo]" "transformers==4.57.1" einops accelerate

mkdir -p checkpoints
if [[ -n "${ORIN_CKPT_FROM:-}" ]]; then
  log "copying checkpoints from $ORIN_CKPT_FROM"
  rsync -a --info=progress2 "$ORIN_CKPT_FROM"/ checkpoints/
else
  source .venv/bin/activate
  [[ -d checkpoints/RLinf-Pi05-LIBERO-130-fullshot-SFT ]] || hf download RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT --exclude optimizer.pt --local-dir checkpoints/RLinf-Pi05-LIBERO-130-fullshot-SFT
  [[ -f checkpoints/sam3/sam3.pt ]] || modelscope download --model facebook/sam3 sam3.pt --local_dir checkpoints/sam3
  [[ -d checkpoints/Molmo2-8B ]] || hf download allenai/Molmo2-8B --local-dir checkpoints/Molmo2-8B
  deactivate
fi

[[ -f env/.env ]] || cp env/.env.example env/.env
add() { grep -q "^$1=" env/.env || echo "$1=$2" >> env/.env; }
add MOLMO_CHECKPOINT_PATH '${RS_ROOT}/checkpoints/Molmo2-8B'
add MOLMO_PYTHON '${RS_ROOT}/.venv-molmo/bin/python'
add SERVICE_THREADS 2
add CUDA_DEVICE 0
for v in .venv .venv-molmo; do
  sp=$($v/bin/python -c "import site; print(site.getsitepackages()[0])")
  cp env/thor/rs_thor_cudnn.py "$sp/rs_thor_cudnn.py"
  echo "import rs_thor_cudnn" > "$sp/rs_thor_cudnn.pth"
done
add RS_DISABLE_CUDNN 1
add RS_GPU_SAMPLER tegra
RS_DISABLE_CUDNN=1 .venv/bin/python -c "import torch; assert not torch.backends.cudnn.enabled; c=torch.nn.Conv2d(3,8,14,stride=14).cuda(); c(torch.randn(1,3,224,224,device='cuda')); torch.cuda.synchronize(); print('conv ok without cuDNN')"
if command -v tegrastats >/dev/null && timeout 3 tegrastats --interval 1000 2>/dev/null | grep -q RAM; then echo "tegrastats ok"; else echo "WARN: tegrastats not usable; use RS_GPU_SAMPLER=none (timing only)"; fi
if [[ "${ORIN_EPISODES:-0}" == 1 ]]; then
  log "LIBERO-PRO assets + EGL check"
  .venv/bin/liberopro-download-assets --skip-existing
  MUJOCO_GL=egl PYOPENGL_PLATFORM=egl .venv/bin/python -c "import mujoco; m=mujoco.MjModel.from_xml_string('<mujoco><worldbody><light pos=\"0 0 1\"/><geom size=\".1\"/></worldbody></mujoco>'); r=mujoco.Renderer(m,64,64); d=mujoco.MjData(m); mujoco.mj_forward(m,d); r.update_scene(d); print('EGL render ok', r.render().shape)"
fi
log "done"
