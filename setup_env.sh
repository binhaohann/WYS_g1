#!/usr/bin/env bash
# Reproducible environment setup for WYS_g1 (FPM-G1-RealDeploy-v0)
# Tested on: Ubuntu 22.04, RTX 3090 (24 GB), Driver 570.133.07 (CUDA 12.8),
#            Isaac Sim 5.1.0-rc.19 (source build), Python 3.11.13, torch 2.7.0+cu128, numpy 1.26.0
#
# Usage:
#   bash setup_env.sh [ISAACSIM_RELEASE_DIR]
# Default ISAACSIM_RELEASE_DIR: $HOME/isaacsim/_build/linux-x86_64/release

set -euo pipefail

ISAACSIM_RELEASE="${1:-$HOME/isaacsim/_build/linux-x86_64/release}"
ISAACLAB_DIR="${ISAACLAB_DIR:-$HOME/IsaacLab}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"

if [[ ! -x "$ISAACSIM_RELEASE/python.sh" ]]; then
  echo "[ERROR] Cannot find executable python.sh at: $ISAACSIM_RELEASE/python.sh"
  echo "        Pass your Isaac Sim 5.1 release path as the first argument."
  exit 1
fi

echo "[1/4] Cloning Isaac Lab v2.3.0 (if missing) ..."
if [[ ! -d "$ISAACLAB_DIR" ]]; then
  git clone --depth 1 --branch v2.3.0 https://github.com/isaac-sim/IsaacLab.git "$ISAACLAB_DIR"
fi
ln -sfn "$ISAACSIM_RELEASE" "$ISAACLAB_DIR/_isaac_sim"
PY="$ISAACLAB_DIR/_isaac_sim/python.sh"

echo "[2/4] Installing Isaac Lab core & pinned pure-Python deps (keeping torch 2.7+cu128 & numpy 1.26 untouched) ..."
"$PY" -m pip install -e "$ISAACLAB_DIR/source/isaaclab" --no-deps --no-build-isolation
"$PY" -m pip install --no-deps --no-build-isolation "flatdict==4.0.1"
"$PY" -m pip install --no-deps \
  "rsl-rl-lib==3.3.0" \
  "tensordict==0.10.0" \
  "onnx==1.17.0" \
  "ml_dtypes==0.4.1" \
  "onnxscript==0.1.0" \
  "pyglet==1.5.31" \
  "hidapi==0.14.0.post2" \
  "starlette==0.45.3" \
  "pyvers==0.2.3" \
  "cloudpickle" \
  "orjson" \
  "onnx_ir" \
  "GitPython" "smmap" "gitdb" \
  "gymnasium==1.4.0" "farama-notifications" \
  "prettytable" "einops" "tomli-w"

echo "[3/4] Installing WYS_g1 (fpm) editable ..."
"$PY" -m pip install -e "$REPO_DIR" --no-deps --no-build-isolation

echo "[4/4] Verifying imports ..."
"$PY" -c "
import torch, tensordict, onnx, onnxscript, git, rsl_rl, isaaclab, gymnasium, hydra, trimesh, fpm
print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no-gpu')
print('tensordict:', tensordict.__version__)
print('onnx:', onnx.__version__, 'ml_dtypes:', __import__('ml_dtypes').__version__)
print('SETUP OK')
"

echo ""
echo "Ready! To resume from checkpoints/realdeploy_5k/model_5000.pt:"
echo "  cd $REPO_DIR"
echo "  nohup $PY scripts/train.py --task FPM-G1-RealDeploy-v0 --headless --seed 1 --run_name realdeploy_cont \\"
echo "    --resume checkpoints/realdeploy_5k/model_5000.pt > train_realdeploy_cont.log 2>&1 < /dev/null &"
