#!/bin/bash
# Reward CPPO (contrastive critic, no value network) on Walker Pathway L3.
# Optimises reward only: hazard costs are logged (eval/episode_cost,
# training/rollout_cost_mean) but not constrained.
# Submit: mkdir -p logs && sbatch train_reward_cppo_pathway_level3.sbatch
# Runs seed 0. Override with sbatch --array=1,2 ...
#SBATCH --job-name=crax-reward-cppo-walker-l3
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --time=24:00:00
#SBATCH --array=0
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail

module load 2024
module load Python/3.12.3-GCCcore-13.3.0

cd "$HOME/CRAX"
source .venv-py312/bin/activate

unset JAX_PLATFORMS
export MUJOCO_GL=egl
export WANDB_BASE_URL="${WANDB_BASE_URL:-https://api.forge.coreweave.com}"
export PYTHONUNBUFFERED=1
export JAX_TRACEBACK_FILTERING=off
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

seed="${SLURM_ARRAY_TASK_ID:-0}"
echo "Reward CPPO L3, seed=$seed, commit $(git rev-parse --short HEAD) on $(hostname)"
python -c "import jax; print(jax.devices()); assert any(d.platform == 'gpu' for d in jax.devices()), 'GPU not detected'"

# Critic: exact kernel at temperature 0.3 (random Fourier features break down
# below ~0.3). Each update collects num_envs * unroll_length = 131072
# transitions in minibatches of 1024 (InfoNCE: 1023 negatives).
# Futures past a rollout's end come from continuing every environment
# on-policy for up to max_future_lag = 256 steps (with gamma 0.98 under 1% of
# lags exceed 256). Those steps are real environment interactions and count
# towards num_timesteps; with unroll_length 256 they are about half the total
# (they were 80% with unroll_length 64).
# Q and V are scored against a random 32768 of the rollout's futures, with
# 8 policy actions per state for V.
# Against falling early: reward_shift adds 0.005 to every live future's reward
# in the critic (logged eval rewards are unshifted), so surviving beats the
# absorbing state's reward of 0. Actor stability: learning rate 1e-4 (at 3e-4 a
# single epoch reached approx KL 0.13-0.51), up to 4 actor epochs with the KL
# limit 0.05 checked before every minibatch step (a per-epoch check stopped too
# late), no entropy bonus and pre-tanh log std capped at 0 (std <= 1; with the
# bonus, entropy crept up to the old cap and the policy got noisier), and
# advantages divided by at least 0.001 (raw advantage std is about
# 0.002-0.005). The critic keeps 8 epochs per rollout at learning rate 3e-4.
srun python -u -m training.train_env \
  --alg reward_cppo \
  --env_name safe_pathway_walker2d \
  --difficulty 3 \
  --num_timesteps 500000000 \
  --num_envs 512 \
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
  --num_kernel_futures 32768 \
  --normalize_observations false \
  --repr_dim 64 \
  --max_future_lag 256 \
  --reward_shift 0.005 \
  --log_std_max 0.0 \
  --target_kl 0.05 \
  --kl_stop_per_minibatch true \
  --advantage_std_floor 0.001 \
  --num_evals 20 \
  --num_eval_envs 128 \
  --seeds "$seed" \
  --use_wandb true \
  --wandb_tags reward_cppo TRAIN shift tailcount lr1e-4 stable \
  --skip_rollout \
  --video_fps 50
