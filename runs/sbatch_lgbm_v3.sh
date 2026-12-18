#!/bin/bash
#SBATCH --job-name=bf_lgbm_v3
#SBATCH --account=def-aevans
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# LightGBM brain-state forecast, v3 (v2 design with the corrected validation).
# Runs scripts/lgbm_forecast_v3.py, generated from notebooks/6-Forecast-LightGMB-v3.ipynb
# (python3 scripts/export_notebooks.py after editing the notebook).
#
# Submit from the repository root:   sbatch runs/sbatch_lgbm_v3.sh
#
# Do not run the notebook's fit on a login node: the per-user process limit there kills the
# parallel workers ("pthread_create failed", TerminatedWorkerError).
#
# Workers: SLURM_CPUS_PER_TASK / LGBM_THREADS (4) parallel fits, 4 threads each.
#
# Outputs
#   figures/lgbm_v3/            figures (png + pdf)
#   outputs/forecast_lgbm_v3/   coverage, F1 per split, mean and SD tables

set -euo pipefail
mkdir -p logs

module load apptainer

# ---- PATHS --------------------------------------------------------------
PROJECT_DIR=/home/tamires/projects/rpp-aevans-ab/tamires/BrainForecast
DATA_ROOT=/home/tamires/projects/rpp-aevans-ab/tamires          # inputs, cohorts
SIF=/home/tamires/projects/rpp-aevans-ab/tamires/singularity/cinematic_forecast_cuda.sif

export BRAINFORECAST_INPUTS=${PROJECT_DIR}/inputs
export BRAINFORECAST_PARTICIPANTS=${DATA_ROOT}/cohorts/ds002837/participants.tsv
export BRAINFORECAST_OUT=${PROJECT_DIR}/outputs/forecast_lgbm_v3
export BRAINFORECAST_FIGS=${PROJECT_DIR}/figures/lgbm_v3
# -------------------------------------------------------------------------

echo "=== LightGBM forecast v3 ==="
echo "Job ID  : ${SLURM_JOB_ID} on $(hostname), ${SLURM_CPUS_PER_TASK} CPUs"
echo "Inputs  : ${BRAINFORECAST_INPUTS}"
echo "Outputs : ${BRAINFORECAST_OUT}"
echo "Figures : ${BRAINFORECAST_FIGS}"
echo "Commit  : $(git -C "${PROJECT_DIR}" rev-parse --short HEAD 2>/dev/null || echo unknown)"

apptainer exec \
  --bind "${DATA_ROOT}:${DATA_ROOT}" \
  --bind "/home/tamires/scratch:/home/tamires/scratch" \
  "${SIF}" \
  bash -lc "
    cd '${PROJECT_DIR}' &&
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 &&
    export MPLBACKEND=Agg &&
    python3 -u scripts/lgbm_forecast_v3.py
  "

echo "v3 finished. Figures in ${BRAINFORECAST_FIGS}, tables in ${BRAINFORECAST_OUT}"

# ── SLURM resource accounting ─────────────────────────────────────────────
sleep 30
USAGE_FILE="${BRAINFORECAST_OUT}/slurm_usage_${SLURM_JOB_ID}.txt"
{
  echo "=== job ${SLURM_JOB_ID} (${SLURM_JOB_NAME}) ==="
  echo "--- seff ---"
  seff "${SLURM_JOB_ID}" 2>/dev/null || echo "seff unavailable"
  echo
  echo "--- sacct ---"
  sacct -j "${SLURM_JOB_ID}" --units=G \
    --format=JobID,JobName,Elapsed,Timelimit,ReqMem,MaxRSS,MaxVMSize,AllocCPUS,TotalCPU,State \
    2>/dev/null || echo "sacct unavailable"
} | tee "${USAGE_FILE}"
echo "Wrote SLURM accounting to ${USAGE_FILE}"
