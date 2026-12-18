#!/usr/bin/env python3
# GENERATED from notebooks/6-Forecast-LightGMB-v3.ipynb by scripts/export_notebooks.py -- edit the notebook, then re-export.
# Run through SLURM: sbatch runs/sbatch_lgbm_v3.sh

# %% [markdown]
# # Brain-state forecast with LightGBM — v3 (corrected validation)
#
# Same data, features and model as `6-Forecast-LightGMB-v2.ipynb`, with four fixes to the temporal logic.
#
# | # | v2 | v3 |
# |---|----|----|
# | 1 | Persistence baseline copied **s(t−1)** to predict s(t+h), so it really forecast h+1 steps ahead. The models never saw s(t) either. | **s(t) is known at time t.** The baseline copies s(t), and s(t) joins the model's state history: s(t), s(t−1) … s(t−10). |
# | 2 | No gap between train and test. The last h training samples had targets s(t+h) **inside the test period**, and adjacent 300-s windows share data. | **Purge + embargo:** a training sample is kept only if its target ends before the test period, with `EMBARGO` extra samples so no training label shares fMRI data with a test window. |
# | 3 | Early-stopping set = last 20 % of training *rows in subject-ID order*, i.e. a block of subjects, not later time. | Early-stopping set = **last 20 % in time of each subject's training samples**, with the same purge. |
# | 4 | Each estimator built its own row mask, and late horizons were plotted even when the test set held 1–2 movies. | **One common row mask** for every estimator; test coverage (samples, subjects, movies) is recorded per horizon, and horizons below `MIN_TEST_MOVIES` are flagged on the plot. |
#
# The pipeline, per horizon h and split point f:
#
# ```
# each subject:  |warm-up|........ train .........|purge h+E|....... test .......|no target|
#                         |---- fit ----|purge|val|
# features at t  ->  LightGBM_h  ->  s(t+h)
# ```

# %% [markdown]
# ### Env

# %%
import os, sys, time
from pathlib import Path

# Thread caps go before numpy is imported: each parallel worker fits LightGBM with LGBM_THREADS
# threads; BLAS / OpenMP must not add threads of their own.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import pandas as pd
import numpy as np
import matplotlib
INTERACTIVE = "ipykernel" in sys.modules          # notebook, or `python scripts/lgbm_forecast_v3.py`
if not INTERACTIVE:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score, confusion_matrix, ConfusionMatrixDisplay
from lightgbm import LGBMClassifier, early_stopping
from joblib import Parallel, delayed


def _find_repo():
    starts = [Path(__file__).resolve().parent] if "__file__" in globals() else []
    for start in starts + [Path.cwd()]:
        for p in (start, *start.parents):
            if (p / "notebooks" / "forecast_lgbm.py").exists():
                return p
    raise FileNotFoundError("run this from inside the BrainForecast repository")


REPO = _find_repo()

if not INTERACTIVE:                                # as a script, tables are printed
    def display(obj):
        print(obj.to_string() if hasattr(obj, "to_string") else obj, flush=True)


def save_fig(fig, name):
    # png + pdf in FIG_DIR; shown in the notebook, closed in a script
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    print("figure:", FIG_DIR / f"{name}.png", flush=True)
    if INTERACTIVE:
        plt.show()
    else:
        plt.close(fig)

# %% [markdown]
# ### Config — everything you tune lives here

# %%
# ---- Target -------------------------------------------------------------
TARGET = "ThresholdCluster_pca3_8"     # discrete brain-state target (classification)

# ---- Feature selection by prefix ---------------------------------------
BRAIN_PREFIXES = ["umap"]              # brain features to use as-is (skip raw UDFC_)
STIM_PREFIXES  = ["mov_"]              # used only if STIM_FEATURES is empty

# ---- Explicit stimulus feature list (overrides STIM_PREFIXES if non-empty) --
STIM_FEATURES = [
    "mov_surprise_audio_spec",
    "mov_surprise_narrative",
    "mov_surprise_L1", "mov_uncertainty_L1",
    "mov_surprise_L2", "mov_uncertainty_L2",
    "mov_surprise_L3", "mov_uncertainty_L3",
    "mov_surprise_L4", "mov_uncertainty_L4",
    "mov_uncertainty_semantic",
]

# ---- Stimulus handling mode (see v2 for details) ------------------------
STIM_MODE = "pca_per_channel"   # "raw" | "pca_per_channel" | "pca_global"
STIM_PCA_PER_CHANNEL = 10
STIM_PCA_GLOBAL      = 100

# ---- Temporal feature engineering (counted in SAMPLES, not seconds) -----
N_PREV_STATES   = 10   # s(t-1) ... s(t-10); s(t) itself is always included (fix 1)
ROLL_WINDOW     = 10   # rolling mean/std window of the latents, includes t
MAX_FUTURE_LAG  = 18   # forecast horizons h = 1 .. this

# ---- Validation ---------------------------------------------------------
REPEATS         = [0.68, 0.70, 0.72]  # forward split points (fraction of each subject's samples)
EMBARGO         = 1    # fix 2: samples between the last training TARGET and the first test sample.
                       # Windows are 300 s and start 100-200 s apart: a window overlaps the next
                       # one only, so EMBARGO = 1 means no training label shares data with a test window.
VAL_FRAC        = 0.2  # fix 3: last 20 % (in time) of each subject's training samples -> early stopping
MIN_TEST_MOVIES = 5    # fix 4: horizons whose test set covers fewer movies are flagged on the plot

# ---- HRF alignment ------------------------------------------------------
HRF_SHIFT_S = 0        # per-interval grid (~100 s rows): a 4 s HRF shift is sub-resolution

# %% [markdown]
# ### Load

# %%
# Paths can be overridden with environment variables (used to test the notebook on synthetic data).
BASE = os.environ.get("BRAINFORECAST_INPUTS",
                      "/home/tamires/projects/rpp-aevans-ab/tamires/BrainForecast/inputs")
PARTICIPANTS_TSV = os.environ.get("BRAINFORECAST_PARTICIPANTS",
                                  "/home/tamires/projects/rpp-aevans-ab/tamires/cohorts/ds002837/participants.tsv")
OUT_DIR = Path(os.environ.get("BRAINFORECAST_OUT", REPO / "outputs" / "forecast_lgbm_v3"))   # tables
FIG_DIR = Path(os.environ.get("BRAINFORECAST_FIGS", REPO / "figures" / "lgbm_v3"))           # figures of this model

brain = pd.read_parquet(f"{BASE}/brain_observed_dynamic_per_interval.parquet")
stimuli = pd.read_parquet(f"{BASE}/known_stimuli_per_interval.parquet")
participants = pd.read_csv(PARTICIPANTS_TSV, sep="\t")

print("brain   :", brain.shape, "| keys:", [c for c in ["cohort","sub","movie","time_s"] if c in brain.columns])
print("stimuli :", stimuli.shape)
print("target present:", TARGET in brain.columns)

# %% [markdown]
# ### Identity + movie mapping

# %%
# participants.task is the movie each subject watched -> the stimulus join key.
participants = participants.copy()
participants["sub"] = range(1, len(participants) + 1)
participants = participants[participants["sub"].isin(brain["sub"].unique())]

sub_to_movie = participants.set_index("sub")["task"].rename("movie")
if "movie" not in brain.columns:
    brain = brain.merge(sub_to_movie, left_on="sub", right_index=True, how="left")

# composite subject identity
if "cohort" in brain.columns:
    brain["__uid__"] = brain["cohort"].astype(str) + "/" + brain["sub"].astype(str)
else:
    brain["__uid__"] = brain["sub"].astype(str)

le_movie = LabelEncoder()   # kept for reference; NOT a model feature
brain["movie_enc"] = le_movie.fit_transform(brain["movie"].astype(str))
print("subjects:", brain["__uid__"].nunique(), "| movies:", brain["movie"].nunique())

# %% [markdown]
# ### Resolve feature columns

# %%
import re
from collections import defaultdict

def cols_with_prefix(df, prefixes, exclude=()):
    return [c for c in df.columns
            if c not in exclude and any(str(c).startswith(p) for p in prefixes)]

KEYS = ["cohort", "sub", "movie", "time_s", "__uid__", "movie_enc", TARGET]
brain_feature_cols = cols_with_prefix(brain, BRAIN_PREFIXES, exclude=KEYS)
if STIM_FEATURES:
    missing = [c for c in STIM_FEATURES if c not in stimuli.columns]
    assert not missing, f"these STIM_FEATURES are not in the stimulus table: {missing}"
    stim_feature_cols = list(STIM_FEATURES)
else:
    stim_feature_cols = cols_with_prefix(stimuli, STIM_PREFIXES, exclude=("movie", "time_s"))

print(f"brain features ({BRAIN_PREFIXES}): {len(brain_feature_cols)} -> {brain_feature_cols}")
print(f"stim  features: {len(stim_feature_cols)}")
assert brain_feature_cols and stim_feature_cols

# channel parsing, used by STIM_MODE = "pca_per_channel"
STIM_CHANNELS = ["L1", "L2", "L3", "L4", "semantic", "narrative",
                 "audio_mel", "audio_spec", "audio_onset",
                 "emotion", "faces", "motion"]
STIM_METRICS  = ["surprise", "uncertainty", "interaction"]

def stim_channel_of(col):
    body = col[4:] if col.startswith("mov_") else col
    for m in STIM_METRICS:
        if body.startswith(m + "_"):
            rest = body[len(m) + 1:]
            for ch in sorted(STIM_CHANNELS, key=len, reverse=True):
                if rest == ch or rest.startswith(ch):
                    return ch
            return "misc_scalar"
    stripped = re.sub(r"_\d+$", "", body)
    for ch in sorted(STIM_CHANNELS, key=len, reverse=True):
        if stripped == ch:
            return ch
    return "misc_scalar"

stim_channels = defaultdict(list)
for c in stim_feature_cols:
    stim_channels[stim_channel_of(c)].append(c)
print("stimulus channels:", {k: len(v) for k, v in stim_channels.items()})

# %% [markdown]
# ### Exact join on (movie, time_s)

# %%
stim_join = stimuli[["movie", "time_s"] + stim_feature_cols].copy()
if HRF_SHIFT_S:
    stim_join["time_s"] = stim_join["time_s"] + HRF_SHIFT_S

before = len(brain)
df = brain.merge(stim_join, on=["movie", "time_s"], how="left")
assert len(df) == before, "row count changed -> duplicate (movie,time_s) keys in stimulus"
unmatched = df[stim_feature_cols[0]].isna().sum()
print(f"exact join: {100*(1-unmatched/len(df)):.1f}% matched ({unmatched}/{len(df)} unmatched)")

# %% [markdown]
# ### Temporal feature engineering
#
# Everything in the feature set must be **known at time t**. The brain state of the current window, s(t), is known at t: it is computed from the same window as the current UMAP latents. v2 left it out (fix 1).
#
# Feature set at t:
# * UMAP latents at t (10)
# * brain-state history s(t), s(t−1) … s(t−10) (11)
# * rolling mean and SD of the latents over samples t−9 … t (20)
# * movie stimulus over the same window as t (11)

# %%
df = df.sort_values(["__uid__", "time_s"]).reset_index(drop=True)
df["__pos__"] = df.groupby("__uid__").cumcount()          # sample index within the subject's session

# s(t): the current brain state, known at time t
df["brain_state_now"] = df[TARGET]

prev_state_cols = []
for lag in range(1, N_PREV_STATES + 1):
    c = f"brain_state_previous_{lag}"
    df[c] = df.groupby("__uid__")["brain_state_now"].shift(lag)
    prev_state_cols.append(c)
state_cols = ["brain_state_now"] + prev_state_cols          # s(t), s(t-1), ..., s(t-10)

brain_roll_cols = []
for col in brain_feature_cols:
    g = df.groupby("__uid__")[col]
    df[f"{col}_mov_avg"] = g.transform(lambda x: x.rolling(ROLL_WINDOW).mean())
    df[f"{col}_mov_std"] = g.transform(lambda x: x.rolling(ROLL_WINDOW).std())
    brain_roll_cols += [f"{col}_mov_avg", f"{col}_mov_std"]

# targets: s(t+h), shifted within subject
for lag in range(1, MAX_FUTURE_LAG + 1):
    df[f"brain_state_future_{lag}"] = df.groupby("__uid__")["brain_state_now"].shift(-lag)

brain_signal = brain_feature_cols + state_cols + brain_roll_cols
model_cols   = brain_signal + stim_feature_cols

# one step = one sample; on this grid starts alternate +100 / +200 s
STEP_S   = df.groupby("__uid__")["time_s"].diff().mean()
STEP_MIN = STEP_S / 60
print(f"brain_signal: {len(brain_signal)} features | + stimulus: {len(model_cols)}")
print(f"mean step between samples: {STEP_S:.0f} s = {STEP_MIN:.2f} min")

# %% [markdown]
# ### Forward split with purge and embargo
#
# `forward_split` is used twice: train vs test, then (inside the training set) fit vs early-stopping validation.
#
# For a subject whose first held-out sample is at position `j`, a sample at position `i` is used for training only if
#
# ```
# i + h + EMBARGO < j
# ```
#
# Its target s(i+h) then lies before the held-out block, and at least `EMBARGO` samples away from it. Test samples are not trimmed: their lags and rolling windows legitimately reach back into the training period, because at forecast time the past is observed.

# %%
def forward_split(meta, frac, h, embargo):
    # meta: rows with '__uid__' and '__pos__'. Returns boolean arrays (early, late).
    # late  = rows after the first `frac` of each subject's rows (held out)
    # early = rows before it whose target at pos+h ends > `embargo` samples before the first late row
    uid = meta["__uid__"]
    pos = meta["__pos__"]
    rank = pos.groupby(uid).rank(method="first", pct=True)
    late = rank > frac
    first_late = pos.where(late).groupby(uid).transform("min").fillna(np.inf)
    early = (~late) & (pos + h + embargo < first_late)
    return early.to_numpy(copy=True), late.to_numpy(copy=True)


# sanity check on one horizon: no training target reaches the test block
_h = 6
_tr, _te = forward_split(df, 0.70, _h, EMBARGO)
_last_target = (df.loc[_tr, "__pos__"] + _h).groupby(df.loc[_tr, "__uid__"]).max()
_first_test  = df.loc[_te, "__pos__"].groupby(df.loc[_te, "__uid__"]).min()
_gap = (_first_test - _last_target).dropna()
assert (_gap > EMBARGO).all()
print(f"h={_h}: min gap between last training target and first test sample = {int(_gap.min())} samples")
_ex = df["__uid__"].iloc[0]
_m = (df["__uid__"] == _ex).to_numpy()
print(f"example {_ex}: {_m.sum()} samples | train positions {df.loc[_m & _tr, '__pos__'].min()}..{df.loc[_m & _tr, '__pos__'].max()}"
      f" (before dropping NaN history) | test from {df.loc[_m & _te, '__pos__'].min()}")

# %% [markdown]
# ### Models, baselines and the horizon loop

# %%
if "SLURM_JOB_ID" not in os.environ:
    print("WARNING: not inside a SLURM job. On a login node the per-user process limit kills the "
          "parallel workers; submit `sbatch runs/sbatch_lgbm_v3.sh` instead.", flush=True)
if os.environ.get("SLURM_CPUS_PER_TASK"):
    N_CPUS = int(os.environ["SLURM_CPUS_PER_TASK"])
else:
    N_CPUS = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
LGBM_THREADS = 4
N_JOBS       = max(1, N_CPUS // LGBM_THREADS)

LAGS = list(range(1, MAX_FUTURE_LAG + 1))

EST_BOTH   = "Brain dynamics + stimulus"
EST_BRAIN  = "Brain dynamics only"
EST_STIM   = "Stimulus only"
EST_LAST   = "Current state + stimulus"
EST_COPY   = "Copy of current brain state"
EST_COPY_V2 = "Copy of state at t-1 (v2 baseline)"
EST_SHUF   = "Shuffled"


def _make_model():
    return LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=31,
        n_jobs=LGBM_THREADS, force_col_wise=True, verbose=-1,
    )


def _pca_block(Xtr_raw, Xte_raw, n_comp, seed, tag):
    # Fit scaler+PCA on TRAIN only; transform both.
    sc = StandardScaler().fit(Xtr_raw.values)
    k = min(n_comp, Xtr_raw.shape[1], max(2, Xtr_raw.shape[0] - 1))
    pca = PCA(n_components=k, random_state=seed).fit(sc.transform(Xtr_raw.values))
    def tf(X):
        return pd.DataFrame(pca.transform(sc.transform(X.values)), index=X.index,
                            columns=[f"{tag}_pca_{i}" for i in range(k)])
    return tf(Xtr_raw), tf(Xte_raw)


def stim_transform(df, idx_tr, idx_te, seed):
    # Stimulus features fit on TRAIN rows only. With the 11 scalar features every
    # channel has <= STIM_PCA_PER_CHANNEL columns, so "pca_per_channel" passes them through raw.
    Xtr_all = df.loc[idx_tr, stim_feature_cols]
    Xte_all = df.loc[idx_te, stim_feature_cols]
    if STIM_MODE == "raw":
        return Xtr_all, Xte_all
    if STIM_MODE == "pca_global":
        return _pca_block(Xtr_all, Xte_all, STIM_PCA_GLOBAL, seed, "stim")
    if STIM_MODE == "pca_per_channel":
        tr_parts, te_parts = [], []
        for chan, cols in stim_channels.items():
            if len(cols) <= STIM_PCA_PER_CHANNEL:
                tr_parts.append(Xtr_all[cols]); te_parts.append(Xte_all[cols])
            else:
                Ptr, Pte = _pca_block(Xtr_all[cols], Xte_all[cols], STIM_PCA_PER_CHANNEL, seed, f"stim_{chan}")
                tr_parts.append(Ptr); te_parts.append(Pte)
        return pd.concat(tr_parts, axis=1), pd.concat(te_parts, axis=1)
    raise ValueError(f"unknown STIM_MODE: {STIM_MODE}")


def fit_score(df, Xtr, ytr, Xte, yte, h):
    # Fit with early stopping on the last VAL_FRAC (in time) of each subject's training
    # samples, purged like the outer split (fix 3). Returns macro-F1 on the test rows.
    if len(Xtr) < 20 or len(Xte) < 5 or ytr.nunique() < 2:
        return np.nan
    fit_m, val_m = forward_split(df.loc[Xtr.index], 1 - VAL_FRAC, h, EMBARGO)
    val_m = val_m & ytr.isin(set(ytr[fit_m])).to_numpy()   # LightGBM cannot score unseen classes
    m = _make_model()
    if fit_m.sum() >= 20 and val_m.sum() >= 5 and ytr[fit_m].nunique() >= 2:
        m.fit(Xtr[fit_m], ytr[fit_m], eval_set=[(Xtr[val_m], ytr[val_m])],
              callbacks=[early_stopping(stopping_rounds=20, verbose=False)])
    else:                                              # too little data for an inner split
        m.fit(Xtr, ytr)
    return f1_score(yte, m.predict(Xte), average="macro")


def run_lag_repeat(df, h, frac, rep_idx):
    tgt = f"brain_state_future_{h}"
    # one common row mask for every estimator (fix 4): full history, stimulus and target present
    valid = df[model_cols + [tgt]].notna().all(axis=1).to_numpy()
    period_tr, period_te = forward_split(df, frac, h, EMBARGO)   # fix 2
    tr_m, te_m = period_tr & valid, period_te & valid
    idx_tr, idx_te = df.index[tr_m], df.index[te_m]
    y_tr, y_te = df.loc[idx_tr, tgt], df.loc[idx_te, tgt]

    coverage = {"n_train": int(tr_m.sum()), "n_test": int(te_m.sum()),
                "n_test_subjects": int(df.loc[idx_te, "__uid__"].nunique()),
                "n_test_movies": int(df.loc[idx_te, "movie"].nunique())}

    scores = dict.fromkeys([EST_BOTH, EST_BRAIN, EST_STIM, EST_LAST, EST_COPY, EST_COPY_V2, EST_SHUF], np.nan)
    if len(idx_tr) >= 20 and len(idx_te) >= 5:
        scores[EST_COPY]    = f1_score(y_te, df.loc[idx_te, "brain_state_now"], average="macro")        # fix 1
        scores[EST_COPY_V2] = f1_score(y_te, df.loc[idx_te, "brain_state_previous_1"], average="macro")

        ms = _make_model().fit(df.loc[idx_tr, brain_signal], y_tr)
        y_shuf = y_te.sample(frac=1, random_state=0).to_numpy()
        scores[EST_SHUF] = f1_score(y_shuf, ms.predict(df.loc[idx_te, brain_signal]), average="macro")

        Ptr, Pte = stim_transform(df, idx_tr, idx_te, rep_idx)
        Btr, Bte = df.loc[idx_tr, brain_signal], df.loc[idx_te, brain_signal]
        Str, Ste = df.loc[idx_tr, ["brain_state_now"]], df.loc[idx_te, ["brain_state_now"]]
        scores[EST_BRAIN] = fit_score(df, Btr, y_tr, Bte, y_te, h)
        scores[EST_STIM]  = fit_score(df, Ptr, y_tr, Pte, y_te, h)
        scores[EST_BOTH]  = fit_score(df, pd.concat([Btr, Ptr], axis=1), y_tr,
                                      pd.concat([Bte, Pte], axis=1), y_te, h)
        scores[EST_LAST]  = fit_score(df, pd.concat([Str, Ptr], axis=1), y_tr,
                                      pd.concat([Ste, Pte], axis=1), y_te, h)

    return [{"forecast lag": h, "split": frac, "rep": rep_idx, "estimator": e, "f1": v, **coverage}
            for e, v in scores.items()]


tasks = [(h, frac, r) for h in LAGS for r, frac in enumerate(REPEATS)]
print(f"{len(tasks)} (horizon x split) tasks on {N_JOBS} workers")
t0 = time.perf_counter()
nested = Parallel(n_jobs=N_JOBS, backend="loky", verbose=5)(
    delayed(run_lag_repeat)(df, h, frac, r) for (h, frac, r) in tasks
)
print(f"done in {time.perf_counter()-t0:.1f}s")

df_long = pd.DataFrame([r for sub in nested for r in sub])
df_mean = df_long.pivot_table(index="forecast lag", columns="estimator", values="f1", aggfunc="mean").reindex(LAGS)
df_std  = df_long.pivot_table(index="forecast lag", columns="estimator", values="f1", aggfunc="std").reindex(LAGS)

OUT_DIR.mkdir(parents=True, exist_ok=True)
df_long.to_csv(OUT_DIR / "scores_per_split.csv", index=False)
df_mean.to_csv(OUT_DIR / "f1_mean.csv"); df_std.to_csv(OUT_DIR / "f1_sd.csv")

# %% [markdown]
# ### Test-set coverage per horizon
#
# A test sample at t needs s(t+h), so the last h samples of each session drop out. Sessions are 35–58 samples long and the test block is ~30 % of each, so long horizons are scored on few movies.

# %%
coverage = (df_long.drop_duplicates(["forecast lag", "rep"])
            .groupby("forecast lag")[["n_train", "n_test", "n_test_subjects", "n_test_movies"]]
            .agg(["min", "max"]))
coverage.insert(0, "minutes", np.array(coverage.index) * STEP_MIN)
reliable = coverage[("n_test_movies", "min")] >= MIN_TEST_MOVIES
print(f"horizons with >= {MIN_TEST_MOVIES} test movies in every split: "
      f"h <= {reliable[reliable].index.max()} ({reliable[reliable].index.max()*STEP_MIN:.1f} min)")
coverage.to_csv(OUT_DIR / "coverage.csv")
display(coverage.round(1))

# %% [markdown]
# ### Summary + plot

# %%
order = [EST_BOTH, EST_BRAIN, EST_LAST, EST_STIM, EST_COPY, EST_COPY_V2, EST_SHUF]
rel_idx = reliable[reliable].index
for col in order:
    print(f"{col:38s} mean F1 (reliable horizons) = {df_mean.loc[rel_idx, col].mean():.3f}"
          f"   avg SD = {df_std.loc[rel_idx, col].mean():.3f}")

# %%
estimators_to_plot = {
    EST_BOTH:  "#3a78b5",
    EST_BRAIN: "#e6832b",
    EST_STIM:  "#3c9638",
    EST_COPY:  "#c43b3b",
    # EST_COPY_V2: "#c43b3b80",
    # EST_LAST:  "#7b5ea7",
}

fig, ax = plt.subplots(figsize=(12, 5))
x = df_mean.index.values * STEP_MIN
for est, color in estimators_to_plot.items():
    m = df_mean[est].values
    s = df_std[est].fillna(0.0).values
    ok = ~np.isnan(m)
    ax.plot(x[ok], m[ok], color=color, label=est)
    ax.fill_between(x[ok], (m - s)[ok], (m + s)[ok], color=color, alpha=0.15, lw=0)

if (~reliable).any():
    x0 = (reliable[~reliable].index.min() - 0.5) * STEP_MIN
    ax.axvspan(x0, x.max() + STEP_MIN / 2, color="0.9", zorder=0)
    ax.text(x0 + 0.5, 0.02, f"test set < {MIN_TEST_MOVIES} movies", fontsize=9, color="0.35")

ax.set_xlabel("Forecast horizon (minutes)"); ax.set_ylabel("F1 (macro)")
ax.set_ylim(0, 1); ax.grid(True, linestyle="--", alpha=0.4)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper left")
ax.set_title("Per-subject forward split with purge + embargo (mean ± SD over split points)")
save_fig(fig, "f1_vs_horizon")

# %% [markdown]
# ### Single-horizon deep dive (confusion matrix)

# %%
DEEP_LAG = 6
frac = 0.70
tgt = f"brain_state_future_{DEEP_LAG}"
valid = df[model_cols + [tgt]].notna().all(axis=1).to_numpy()
p_tr, p_te = forward_split(df, frac, DEEP_LAG, EMBARGO)
idx_tr, idx_te = df.index[p_tr & valid], df.index[p_te & valid]

Ptr, Pte = stim_transform(df, idx_tr, idx_te, 0)
X_train = pd.concat([df.loc[idx_tr, brain_signal], Ptr], axis=1)
X_test  = pd.concat([df.loc[idx_te, brain_signal], Pte], axis=1)
y_train, y_test = df.loc[idx_tr, tgt], df.loc[idx_te, tgt]

model = _make_model().fit(X_train, y_train)
y_pred = model.predict(X_test)
print(f"h={DEEP_LAG} ({DEEP_LAG*STEP_MIN:.1f} min) | train {len(idx_tr)} | test {len(idx_te)}")
print("macro-F1 model     :", round(f1_score(y_test, y_pred, average="macro"), 3))
print("macro-F1 copy s(t) :", round(f1_score(y_test, df.loc[idx_te, "brain_state_now"], average="macro"), 3))

labels = np.union1d(y_test.unique(), y_pred)
cm = confusion_matrix(y_test, y_pred, labels=labels)
fig, ax = plt.subplots(figsize=(7, 7))
ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels.astype(int)).plot(ax=ax, colorbar=False)
save_fig(fig, f"confusion_matrix_h{DEEP_LAG}")

# %%
# import shap
# explainer = shap.Explainer(model, X_train)
# shap_values = explainer(X_train)
# shap.summary_plot(shap_values, X_train, max_display=15)
