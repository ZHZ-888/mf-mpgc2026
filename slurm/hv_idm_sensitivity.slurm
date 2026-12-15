#!/bin/bash
#SBATCH --job-name=hv_idm_sensitivity
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=data/raw/hv_idm_sensitivity/logs/out_%A_%a.txt
#SBATCH --error=data/raw/hv_idm_sensitivity/logs/err_%A_%a.txt

# Submit from the project root after creating data/raw/hv_idm_sensitivity/logs.
# sbatch --array=0-74 slurm/hv_idm_sensitivity.slurm [idm|eidm|wiedemann]
set -euo pipefail

MODEL=${1-idm}
case "$MODEL" in
    idm|eidm|wiedemann) ;;
    *)
        echo "Usage: sbatch --array=0-74 $0 [idm|eidm|wiedemann]" >&2
        exit 1
        ;;
esac
cd "$SLURM_SUBMIT_DIR"

METHODS=(fifo rm mpgc)
RAMPS=(600 800 1000 1200 1400)
SEEDS=(0 1 2 3 4)
TASK_ID=${SLURM_ARRAY_TASK_ID:?Submit as an array}
NR=${#RAMPS[@]}
NS=${#SEEDS[@]}
NT=$(("${#METHODS[@]}" * NR * NS))
if (( TASK_ID < 0 || TASK_ID >= NT )); then
    echo "Task ID must be in 0..$((NT - 1))." >&2
    exit 1
fi
METHOD=${METHODS[$((TASK_ID / (NR * NS)))]}
RAMP=${RAMPS[$(((TASK_ID / NS) % NR))]}
SEED=${SEEDS[$((TASK_ID % NS))]}
RUN_TAG="${METHOD}_${MODEL}_r${RAMP}_seed${SEED}"

ROUTE_DIR="$PWD/road_network/multi_lane_motorway/real"
ROUTE_FILE="$ROUTE_DIR/rou_merge_${MODEL}.rou.xml"
if [[ "$METHOD" == rm ]]; then
    ROUTE_FILE="$ROUTE_DIR/rou_merge_rm_${MODEL}.rou.xml"
fi
echo "task=$TASK_ID model=$MODEL method=$METHOD av_p=0.1 m_fr=1500 r_fr=$RAMP seed=$SEED route=$ROUTE_FILE"

module load Python/3.11.3-gimkl-2022a
source /nesi/project/uoa04480/myenv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED="$SEED"

RESULT_DIR="data/raw/hv_${MODEL}_sensitivity/results"
TRAJ_ROOT="/nesi/nobackup/uoa04480/traj/hv_${MODEL}_sensitivity"
if [[ "$MODEL" == idm ]]; then
    TRAJ_ROOT="${HV_IDM_TRAJ_ROOT:-$TRAJ_ROOT}"
fi
export TRAJ_DIR="$TRAJ_ROOT/$RUN_TAG"
export COMP_DIR="$TRAJ_DIR/computation"
export RUN_DIR="$TRAJ_DIR/rl_logs"
mkdir -p "$RESULT_DIR" "$TRAJ_DIR"
OUT_CSV="$RESULT_DIR/$RUN_TAG.csv"
TEMP_DIR=$(mktemp -d "$RESULT_DIR/.$RUN_TAG.XXXXXX")
TEMP_CSV="$TEMP_DIR/result.csv"
trap 'rm -f -- "$TEMP_CSV"; rmdir -- "$TEMP_DIR"' EXIT

python run.py --algo "${METHOD}_multi_lane" --av_p 0.1 --m_fr 1500 --r_fr "$RAMP" \
    --seed "$SEED" --st 1500 --ramp_spr 0.7 --route-file "$ROUTE_FILE" --out_csv "$TEMP_CSV"
mv -f -- "$TEMP_CSV" "$OUT_CSV"
