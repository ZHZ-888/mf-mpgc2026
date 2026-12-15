#!/bin/bash
#SBATCH --job-name=mpgc_ml_simulation
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=output-logs/out_%A_%a.txt
#SBATCH --error=error-logs/err_%A_%a.txt

# Create output-logs and error-logs in the project root before submitting.
# Select the mode-switch function and enable the stop disturbance in the source before submitting.
set -euo pipefail

BATCH=${1:-}
case "$BATCH" in
    probe) LAST_TASK=29 ;;
    density) LAST_TASK=9 ;;
    *)
        echo "Usage: sbatch --array=0-29 $0 probe or sbatch --array=0-9 $0 density" >&2
        exit 1
        ;;
esac

TASK_ID=${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array}
if (( TASK_ID < 0 || TASK_ID > LAST_TASK )); then
    echo "Task ID for $BATCH must be in 0..$LAST_TASK." >&2
    exit 1
fi
JOB_ID=${SLURM_ARRAY_JOB_ID:?Submit as a Slurm array}
SEED=$((TASK_ID % 10))
RUN_TAG="density_seed${SEED}"
WINDOW_ARGS=()
if [[ "$BATCH" == probe ]]; then
    WINDOWS=(3 5 7)
    WINDOW=${WINDOWS[$((TASK_ID / 10))]}
    WINDOW_ARGS=(--mode_trigger_window "$WINDOW")
    RUN_TAG="probe_w${WINDOW}_seed${SEED}"
fi

cd "$SLURM_SUBMIT_DIR"
module load Python/3.11.3-gimkl-2022a
source /nesi/project/uoa04480/myenv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED="$SEED"

BATCH_DIR="$BATCH/$JOB_ID"
RESULT_DIR="data/raw/rule_switch_comparsion/$BATCH_DIR"
export TRAJ_DIR="/nesi/nobackup/uoa04480/traj/rule_switch_comparsion/$BATCH_DIR/$RUN_TAG"
export COMP_DIR="$TRAJ_DIR/computation"
export RUN_DIR="$TRAJ_DIR/rl_logs"
mkdir -p "$RESULT_DIR" "$TRAJ_DIR"
OUT_CSV="$RESULT_DIR/$RUN_TAG.csv"
TEMP_DIR=$(mktemp -d "$RESULT_DIR/.$RUN_TAG.XXXXXX")
TEMP_CSV="$TEMP_DIR/result.csv"
trap 'rm -f -- "$TEMP_CSV"; rmdir -- "$TEMP_DIR"' EXIT

echo "job=$JOB_ID task=$TASK_ID batch=$BATCH run=$RUN_TAG seed=$SEED TRAJ_DIR=$TRAJ_DIR"
python run.py --algo mpgc_multi_lane --av_p 0.1 --r_fr 600 --m_fr 1500 \
    --seed "$SEED" --st 1500 --out_csv "$TEMP_CSV" "${WINDOW_ARGS[@]}"
mv -f -- "$TEMP_CSV" "$OUT_CSV"
