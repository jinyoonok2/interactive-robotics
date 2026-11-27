#!/usr/bin/env bash
# Observation-only Test1 evaluation of a trained grounded_visual_pose_v1 checkpoint.
# Same 120/1 protocol, seeds 42/43/44 and rollout environment as the GT-pose comparison
# (results/diagnostics/visual_oracle_pose_20261110_01). One array task per shard.
#SBATCH --job-name=p2a-grounded-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
set -euo pipefail
TASK_ROOT=/u/xna8aw/workspace/research_projects/interactive-robotics
CKPT="${CKPT:?Set the trained checkpoint}"
STUDY="${STUDY:?Set a fresh study directory}"
SHARDS="${SHARDS:-8}"
EXTRA=()
if [ -n "${NUM_EPISODES:-}" ]; then EXTRA+=(--num-episodes "$NUM_EPISODES"); fi
if [ -n "${EVAL_SEEDS:-}" ]; then EXTRA+=(--eval-seeds $EVAL_SEEDS); fi
export PYTHONPATH="$TASK_ROOT/part2action:$TASK_ROOT/part2action/scripts:$TASK_ROOT/PartInstruct"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PARTGYM_FPS_DEVICE=cpu
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export MPLCONFIGDIR=/tmp/p2a_grounded_eval_mpl
cd "$TASK_ROOT"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"
/p/part2action/envs/partgym_rollout/bin/python part2action/scripts/evaluate_grounded_visual_pose_v1.py \
  --config "$TASK_ROOT/part2action/configs/pose_learning/grounded_visual_pose_v1.yaml" \
  --ckpt "$CKPT" --out-dir "$STUDY/shard_$SHARD" \
  --shards "$SHARDS" --shard-index "$SHARD" "${EXTRA[@]}"
