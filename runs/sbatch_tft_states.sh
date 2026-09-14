#!/bin/bash
#SBATCH --job-name=bf_tft_states
#SBATCH --account=def-aevans
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=30G
#SBATCH --time=20:00:00
#SBATCH --array=0
#SBATCH --output=logs/%x_fold%a_%A.out
#SBATCH --error=logs/%x_fold%a_%A.err

# Brain-STATE classification runner (TFT + channel projection).
# Predicts a future discrete brain state from past brain history +
# interval-aggregated stimulus, on the INTERVAL grid.
#
# What's different from sbatch_tft_complete_projections.sh:
#   * --task-type classification     (metric auto-defaults to f1_macro)
#   * --target-cols ThresholdCluster_pca3_8   (one discrete-state column)
#   * --observed-cols <explicit list>         (brain features, past-only)
#   * INTERVAL input files (brain_observed_dynamic_per_interval.parquet,
#     known_stimuli_per_interval.parquet) — coarser grid than per_second.
#
# Roles + targets are EXPLICIT column lists (no prefix magic in the code,
# see AGREEMENTS.md). Assemble them here, in bash, however you like; the
# package only validates that they exist in the brain table and that
# --observed-cols and --target-cols are disjoint.
#
# To diagnose:
#   grep EXPERIMENT_CONFIG logs/bf_tft_fold*_${SLURM_ARRAY_JOB_ID}.out
#   grep CHANNEL_PROJ      logs/bf_tft_fold*_${SLURM_ARRAY_JOB_ID}.out
#   grep HARDWARE          logs/bf_tft_fold*_${SLURM_ARRAY_JOB_ID}.out
#   grep "bf.train"        logs/bf_tft_fold*_${SLURM_ARRAY_JOB_ID}.out

set -euo pipefail
mkdir -p logs

module load apptainer

# ---- PATHS --------------------------------------------------------------
PROJECT_DIR=/home/tamires/projects/rpp-aevans-ab/tamires/BrainForecast
BASE=${PROJECT_DIR}/inputs
BRAIN_PATH=${BASE}/brain_observed_dynamic_per_interval.parquet
STIMULUS_PATH=${BASE}/known_stimuli_per_interval.parquet
STATIC_PATH=${BASE}/static_participant_features.csv
SIF=/home/tamires/projects/rpp-aevans-ab/tamires/singularity/cinematic_forecast_cuda.sif

# ---- TASK / ROLES / TARGETS ---------------------------------------------
PREDICTORS=tft
TASK_TYPE=classification          # metric auto-defaults to f1_macro

# Target: the discrete brain-state column (exact name, lives in brain table).
TARGET_COLS=ThresholdCluster_pca3_8

# Observed_dynamic: brain features the model sees as past-only history.
# Assemble the EXACT comma-separated list here. Two common ways:
#
#   (a) hardcode the names you want:
#         OBSERVED_COLS=umap0/5,umap1/5,umap2/5,umap3/5,umap4/5
#
#   (b) derive them from the parquet schema in one line, e.g. all ROI
#       columns (the `b_` prefix is just your data-authoring convention;
#       the package never keys on it):
#         OBSERVED_COLS=$(python3 -c "import pyarrow.parquet as pq; \
#cols=pq.ParquetFile('${BRAIN_PATH}').schema.names; \
#print(','.join(c for c in cols if c.startswith('b_')))")
#
# Default below: the five UMAP brain-history components.
OBSERVED_COLS=umap0/5,umap1/5,umap2/5,umap3/5,umap4/5,pca0/5, pca1/5, pca2/5, pca3/5, pca4/5

# ---- DATA / CV ----------------------------------------------------------
WINDOW_MIN=1
HORIZON_MIN=1
STRIDE=3
KNOWN_DYNAMIC_CAP=4947    # full feature set; channel projection compresses it
N_FOLDS=1                 # must match --array size above

# ---- TFT HYPERPARAMETERS ------------------------------------------------
MAX_EPOCHS=4
HIDDEN_SIZE=64
ATTENTION_HEAD_SIZE=4
DROPOUT=0.1
BATCH_SIZE=256
LEARNING_RATE=2.5e-4
NUM_WORKERS=12

# ---- CHANNEL PROJECTION (Algonauts-style) -------------------------------
TFT_CHANNEL_PROJ=1                  # 1 = on, 0 = off (legacy path)
TFT_CHANNEL_PROJ_DIM=32
TFT_CHANNEL_PATTERN='^mov_(?P<channel>.+)_(?P<dim>\d+)$'

# Output verbosity: 0 = basic, 1 = full (also plots).
FULL_OUTPUTS=0

PROJ_TAG=""
if [ "${TFT_CHANNEL_PROJ}" -eq 1 ]; then
  PROJ_TAG="_proj${TFT_CHANNEL_PROJ_DIM}"
fi
OUTPUT_DIR=${PROJECT_DIR}/outputs/tft_states_w${WINDOW_MIN}_h${HORIZON_MIN}_s${STRIDE}${PROJ_TAG}
# -------------------------------------------------------------------------

FOLD_DIR="${OUTPUT_DIR}/fold_${SLURM_ARRAY_TASK_ID}"
mkdir -p "${FOLD_DIR}"

echo "=== Array task ${SLURM_ARRAY_TASK_ID} of ${SLURM_ARRAY_TASK_COUNT} ==="
echo "Job ID    : ${SLURM_JOB_ID} (array job ${SLURM_ARRAY_JOB_ID})"
echo "Fold      : ${SLURM_ARRAY_TASK_ID} of ${N_FOLDS}"
echo "Task      : ${TASK_TYPE}"
echo "Targets   : ${TARGET_COLS}"
echo "Observed  : ${OBSERVED_COLS}"
echo "Window    : ${WINDOW_MIN} min, Horizon: ${HORIZON_MIN} min, Stride: ${STRIDE}"
echo "Known-dyn cap: ${KNOWN_DYNAMIC_CAP}"
echo "TFT hyper : hidden=${HIDDEN_SIZE} heads=${ATTENTION_HEAD_SIZE} bs=${BATCH_SIZE} lr=${LEARNING_RATE} epochs=${MAX_EPOCHS} workers=${NUM_WORKERS}"
echo "Channel proj: ${TFT_CHANNEL_PROJ} (target dim ${TFT_CHANNEL_PROJ_DIM})"
echo "Output    : ${FOLD_DIR}"

FULL_OUTPUTS_FLAG=""
if [ "${FULL_OUTPUTS}" -eq 1 ]; then
  FULL_OUTPUTS_FLAG="--full-outputs"
fi
CHANNEL_PROJ_FLAG=""
if [ "${TFT_CHANNEL_PROJ}" -eq 1 ]; then
  CHANNEL_PROJ_FLAG="--tft-channel-proj"
fi

apptainer exec --nv \
  --bind "${PROJECT_DIR}:${PROJECT_DIR}" \
  --bind "${BASE}:${BASE}" \
  --bind "/home/tamires/scratch:/home/tamires/scratch" \
  "${SIF}" \
  bash -lc "
    cd '${PROJECT_DIR}' &&
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True &&
    export OMP_NUM_THREADS=4 &&
    export MKL_NUM_THREADS=4 &&
    export TOKENIZERS_PARALLELISM=false &&
    python3 -m brain_forecast run \
      --predictors '${PREDICTORS}' \
      --task-type '${TASK_TYPE}' \
      --target-cols '${TARGET_COLS}' \
      --observed-cols '${OBSERVED_COLS}' \
      --brain '${BRAIN_PATH}' \
      --stimulus '${STIMULUS_PATH}' \
      --static '${STATIC_PATH}' \
      --output-dir '${FOLD_DIR}' \
      --window-min ${WINDOW_MIN} \
      --horizon-min ${HORIZON_MIN} \
      --stride ${STRIDE} \
      --known-dynamic-cap ${KNOWN_DYNAMIC_CAP} \
      --fold-idx ${SLURM_ARRAY_TASK_ID} \
      --n-folds ${N_FOLDS} \
      --max-epochs ${MAX_EPOCHS} \
      --hidden-size ${HIDDEN_SIZE} \
      --attention-head-size ${ATTENTION_HEAD_SIZE} \
      --dropout ${DROPOUT} \
      --batch-size ${BATCH_SIZE} \
      --learning-rate ${LEARNING_RATE} \
      --num-workers ${NUM_WORKERS} \
      ${CHANNEL_PROJ_FLAG} \
      --tft-channel-proj-dim ${TFT_CHANNEL_PROJ_DIM} \
      --tft-channel-pattern '${TFT_CHANNEL_PATTERN}' \
      ${FULL_OUTPUTS_FLAG}
  "

echo "Fold ${SLURM_ARRAY_TASK_ID} finished. Outputs in ${FOLD_DIR}."

# ── SLURM resource accounting ─────────────────────────────────────────────
sleep 30
USAGE_FILE="${FOLD_DIR}/slurm_usage.txt"
{
  echo "=== array job ${SLURM_ARRAY_JOB_ID} task ${SLURM_ARRAY_TASK_ID} (fold ${SLURM_ARRAY_TASK_ID}) ==="
  echo "Full job id: ${SLURM_JOB_ID}"
  echo "--- seff ---"
  seff "${SLURM_JOB_ID}" 2>/dev/null || echo "seff unavailable"
  echo
  echo "--- sacct ---"
  sacct -j "${SLURM_JOB_ID}" --units=G \
    --format=JobID,JobName,Elapsed,Timelimit,ReqMem,MaxRSS,MaxVMSize,AllocCPUS,TotalCPU,State \
    2>/dev/null || echo "sacct unavailable"
} | tee "${USAGE_FILE}"
echo "Wrote SLURM accounting to ${USAGE_FILE}"
