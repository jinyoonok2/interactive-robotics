#!/usr/bin/env bash
# GT-pose-trained visual Transformer + supplied static grasp goal (noisy GT or learned cascade).
# Array index = arm * SHARDS + shard. ARMS is a space-separated list of name:source:pos_m:rot_deg.
#SBATCH --job-name=p2a-supplied-pose
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
set -euo pipefail
TASK_ROOT=/u/xna8aw/workspace/research_projects/interactive-robotics
STUDY="${STUDY:?Set a fresh study directory}"
ARMS="${ARMS:?Set arms}"
SHARDS="${SHARDS:-8}"
GROUNDED_RUN=/p/part2action/results/part2action/runs/grounded_visual_pose_v1_runpod_20261126_01
GROUNDED_SHA=0d2f5aadcf83bf12acb8d1032e503a116539679e59dd39bc028ee86c412575fc
read -r -a ARM_LIST <<< "$ARMS"
TASK="${SLURM_ARRAY_TASK_ID:-0}"
ARM="${ARM_LIST[$((TASK / SHARDS))]}"
SHARD=$((TASK % SHARDS))
IFS=: read -r NAME SOURCE POS ROT <<< "$ARM"
EXTRA=()
if [ "$SOURCE" = learned ]; then
  EXTRA+=(--grounded-config "$TASK_ROOT/part2action/configs/pose_learning/grounded_visual_pose_v1.yaml"
          --grounded-ckpt "$GROUNDED_RUN/last.pt" --grounded-ckpt-sha256 "$GROUNDED_SHA")
else
  EXTRA+=(--pos-noise-m "$POS" --rot-noise-deg "$ROT")
fi
if [ -n "${TRIALS:-}" ]; then EXTRA+=(--trial-indices $TRIALS); fi
export PYTHONPATH="$TASK_ROOT/part2action:$TASK_ROOT/part2action/scripts:$TASK_ROOT/PartInstruct"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PARTGYM_FPS_DEVICE=cpu
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export MPLCONFIGDIR=/tmp/p2a_supplied_pose_mpl
cd "$TASK_ROOT"
/p/part2action/envs/partgym_rollout/bin/python part2action/scripts/evaluate_oracle_head_supplied_pose_v1.py \
  --out-dir "$STUDY/$NAME/shard_$SHARD" --goal-source "$SOURCE" \
  --shards "$SHARDS" --shard-index "$SHARD" "${EXTRA[@]}"
