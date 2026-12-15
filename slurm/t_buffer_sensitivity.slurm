#!/bin/bash
#SBATCH --job-name=mpgc_t_buffer
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=output-logs/out_%A_%a.txt
#SBATCH --error=error-logs/err_%A_%a.txt

# Submit from the project root after creating output-logs and error-logs.
# sbatch --array=0-69%30 slurm/t_buffer_sensitivity.slurm
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

T_BUFFERS=(0.5 1.0 1.5 2.0 2.5 3.0 4.0)
SEED_COUNT=10
TASK_ID=${SLURM_ARRAY_TASK_ID:?Submit as an array}
TASK_COUNT=$(("${#T_BUFFERS[@]}" * SEED_COUNT))
if (( TASK_ID < 0 || TASK_ID >= TASK_COUNT )); then
    echo "Task ID must be in 0..$((TASK_COUNT - 1))." >&2
    exit 1
fi
T_BUFFER=${T_BUFFERS[$((TASK_ID / SEED_COUNT))]}
SEED=$((TASK_ID % SEED_COUNT))
RUN_TAG="mpgc_tb${T_BUFFER}_seed${SEED}"

module load Python/3.11.3-gimkl-2022a
source /nesi/project/uoa04480/myenv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED="$SEED"

RESULT_DIR="${COMPARISON_RESULT_DIR:-data/raw/main_res}/t_buffer_sensitivity"
export TRAJ_DIR="${COMPARISON_TRAJ_ROOT:-/nesi/nobackup/uoa04480/traj/ramp_platoon_comparison}/t_buffer_sensitivity/$RUN_TAG"
export COMP_DIR="$TRAJ_DIR/computation"
export RUN_DIR="$TRAJ_DIR/rl_logs"
for model in \
    rf_models/follower_state_prediction_model_260715_ndarray.pkl \
    rl_model/saved_models/se_260909_0724.pt \
    rl_model/saved_models/ce_260909_0724.pt \
    rl_model/saved_models/task_self_gate_v2_latest_tsg_search_8878185_task7.pt; do
    if [[ ! -r "$model" ]]; then
        echo "Missing MPGC model: $model" >&2
        exit 1
    fi
done

mkdir -p "$RESULT_DIR" "$TRAJ_DIR"
OUT_CSV="$RESULT_DIR/$RUN_TAG.csv"
TEMP_DIR=$(mktemp -d "$RESULT_DIR/.$RUN_TAG.XXXXXX")
TEMP_CSV="$TEMP_DIR/result.csv"
trap 'rm -f -- "$TEMP_CSV"; rmdir -- "$TEMP_DIR"' EXIT

echo "task=$TASK_ID t_buffer=$T_BUFFER seed=$SEED m_fr=1500 r_fr=800"
python run.py --algo mpgc_multi_lane --m_fr 1500 --r_fr 800 \
    --t_buffer "$T_BUFFER" --seed "$SEED" --out_csv "$TEMP_CSV"
mv -f -- "$TEMP_CSV" "$OUT_CSV"
