#!/bin/bash
# Single-seed macOS (CPU) counterpart of train_reward_cppo_pathway_level3.sbatch.
# Usage: bash scripts/train_reward_cppo_pathway_macos.sh
# Short local run:
#   NUM_TIMESTEPS=2000000 NUM_ENVS=64 NUM_EVALS=3 NUM_EVAL_ENVS=8 bash scripts/train_reward_cppo_pathway_macos.sh
# Extra arguments are passed through, e.g. ... train_reward_cppo_pathway_macos.sh --temperature 0.5
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
python_bin="${PYTHON:-$repo_root/.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
  echo "Python executable not found: $python_bin (set PYTHON to override)" >&2
  exit 1
fi

export MUJOCO_GL=cgl
export JAX_PLATFORMS=cpu
export PYTHONUNBUFFERED=1
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"

seed="${SEED:-0}"
steps="${NUM_TIMESTEPS:-500000000}"
num_envs="${NUM_ENVS:-512}"
num_evals="${NUM_EVALS:-20}"
num_eval_envs="${NUM_EVAL_ENVS:-128}"
use_wandb="${USE_WANDB:-false}"
# The Q kernel's future subset cannot exceed the rollout (num_envs * 256).
kernel_futures=$(( num_envs * 256 < 32768 ? num_envs * 256 : 32768 ))

echo "Reward CPPO L3: seed=$seed, steps=$steps, environments=$num_envs, evals=$num_evals x $num_eval_envs, W&B=$use_wandb"

# Same settings as the HPC script. num_envs * 256 must be divisible by 1024
# (num_envs a multiple of 4).
exec "$python_bin" -u -m training.train_env \
  --alg reward_cppo \
  --env_name safe_pathway_walker2d \
  --difficulty 3 \
  --num_timesteps "$steps" \
  --num_envs "$num_envs" \
  --unroll_length 256 \
  --batch_size 1024 \
  --num_updates_per_batch 4 \
  --critic_epochs 8 \
  --learning_rate 1e-4 \
  --critic_learning_rate 3e-4 \
  --max_grad_norm 1.0 \
  --discounting 0.98 \
  --clipping_epsilon 0.2 \
  --entropy_cost 0 \
  --temperature 0.3 \
  --num_fourier_features none \
  --num_mc_samples 8 \
  --num_kernel_futures "$kernel_futures" \
  --normalize_observations false \
  --repr_dim 64 \
  --max_future_lag 256 \
  --reward_shift 0.005 \
  --log_std_max 0.0 \
  --target_kl 0.05 \
  --kl_stop_per_minibatch true \
  --advantage_std_floor 0.001 \
  --num_evals "$num_evals" \
  --num_eval_envs "$num_eval_envs" \
  --seeds "$seed" \
  --use_wandb "$use_wandb" \
  --wandb_tags reward_cppo MACOS \
  --skip_rollout \
  --skip_video \
  "$@"
