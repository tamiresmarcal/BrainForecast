#!/usr/bin/env python3
# GENERATED from notebooks/6-Forecast-LightGMB-v6.ipynb by scripts/export_notebooks.py -- edit the notebook, then re-export.
# Run through SLURM: sbatch runs/sbatch_lgbm_v6.sh

# %% [markdown]
# # Brain-state forecast with LightGBM — v6 (Project 1 states, beat persistence first)
#
# v5 on the same data (Project 1 states, per TR, NNDb), changed after its results:
#
# | v5 finding | v6 change |
# |---|---|
# | No learned model beat **copy s(t)**, although s(t) was a feature; dropping the latents often *improved* the fit (overfit with many features) | s(t) and its lags enter as **categorical** features; latents enter at t only (no rolling means / SDs); fewer state lags |
# | Models over-forecast the majority state (≈ 50 % of forecasts vs 29 % of the truth) and collapsed to 1–2 states at long horizons | **balanced class weights**, stronger regularisation (`min_child_samples`, `colsample_bytree`, `reg_lambda`, fewer leaves) |
# | Per-TR states are noisy: copy s(t) fell to chance by 15–30 s and rose again at 60 s | **smoothed target**: the dominant state over the `TARGET_WINDOW` seconds starting at t + h, with the matching baseline **copy of the dominant state over the last `TARGET_WINDOW` s** (check `figures/states_diagnostic/` first) |
# | The only content-specific stimulus gain (leave-one-film-out) used the stimulus at t **and** at t + h: forecast or encoding? | two more variants: **stimulus at t only** (forecast from what has been seen) and **stimulus at t + h only** (encoding of the stimulus at the target time) |
# | The stimulus entered as 10-s and 60-s means only | moving averages of the stimulus over **10 s, 1, 5 and 15 min** before t, and **30 s** at the target time |
# | The `time` scheme has test anchors only up to ~30 min and collapses past ~20 min | default schemes **`films`** (content generalisation) and **`subjects`**; `time` optional |
#
# Everything else (validation, counterfactual controls, chance level, common anchors, bootstrap, leave one family out) is v4/v5's, from `forecast_lgbm.py`.

# %% [markdown]
# ### Env

# %%
import os, sys, time, pickle
from pathlib import Path

# Thread caps go before numpy is imported. Each parallel worker runs one LightGBM fit with
# LGBM_THREADS threads (set in the fit cell); BLAS / OpenMP must not add threads of their own.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
import pandas as pd
import matplotlib
INTERACTIVE = "ipykernel" in sys.modules          # notebook, or `python scripts/lgbm_forecast_v6.py`
if not INTERACTIVE:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed


def _find_repo():
    starts = [Path(__file__).resolve().parent] if "__file__" in globals() else []
    for start in starts + [Path.cwd()]:
        for p in (start, *start.parents):
            if (p / "notebooks" / "forecast_lgbm.py").exists():
                return p
    raise FileNotFoundError("run this from inside the BrainForecast repository")


REPO = _find_repo()
# shared machinery: notebooks/forecast_lgbm.py (also on PYTHONPATH so the parallel workers import it)
LIB_DIR = str(REPO / "notebooks")
sys.path.insert(0, LIB_DIR)
os.environ["PYTHONPATH"] = LIB_DIR + os.pathsep + os.environ.get("PYTHONPATH", "")
import forecast_lgbm as fl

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
# ### Config

# %%
VERSION = "v6"
# ---- Project 1 brain-state space (DecomposingfMRI) -------------------------
P1_OUTPUT_ROOT  = Path(os.environ.get("FMRIDECOMP_OUTPUT_ROOT", "/project/6008063/tamires/DecomposingfMRI/outputs"))
P1_VERSION      = os.environ.get("FMRIDECOMP_MODELLING_VERSION", "v0")
P1_ATLAS        = "yeo7"
P1_WINDOW_S     = -1                          # per-TR frames
P1_STATES       = "ThresholdCluster_umap3_8"  # the 8 states of manuscript 1
P1_COHORT       = "ds002837"
P1_PARTICIPANTS = Path(os.environ.get("FMRIDECOMP_PARTICIPANTS",
                       "/project/6008063/tamires/DecomposingfMRI/config/ds002837_participants.csv"))
LATENT_PREFIXES = ["umap"]

# ---- stimulus per second (DecomposingMovies) and covariates -----------------
MOVIES_ROOT     = Path(os.environ.get("DECOMPOSINGMOVIES_OUTPUTS",
                       "/home/tamires/projects/rpp-aevans-ab/tamires/DecomposingMovies/outputs"))
PARTICIPANTS_TSV = os.environ.get("BRAINFORECAST_PARTICIPANTS",
                                  "/home/tamires/projects/rpp-aevans-ab/tamires/cohorts/ds002837/participants.tsv")
COVARIATES      = ["age", "sex_male"]
OUT_DIR = Path(os.environ.get("BRAINFORECAST_OUT", REPO / "outputs" / "forecast_lgbm_v6"))   # tables, results
FIG_DIR = Path(os.environ.get("BRAINFORECAST_FIGS", REPO / "figures" / "lgbm_v6"))           # figures of this model

# ---- target -----------------------------------------------------------------
TARGET_WINDOW   = 30                          # s: target = dominant state over [t+h, t+h+29]; 1 = the state of one TR

# ---- time grid: one row = one TR = 1 s --------------------------------------
HORIZONS        = [5, 15, 30, 60, 150, 300, 600, 900, 1350, 1800, 2700]   # seconds ahead
STATE_LAGS      = [0, 10, 30, 150]            # categorical (CATEGORICAL_STATE)
OCC_WINDOWS     = [30, 150, 600]
ROLL_WINDOWS    = []                          # latents at t only
ANCHOR_STRIDE   = 10
BRAIN_FAMILIES  = ("hist", "dyn", "lat")      # state history, occupancy/transitions, latents

# ---- stimulus -------------------------------------------------------------
STIM_TIMES      = ("t", "h")
SPLIT_STIM_TIMES = True                       # also fit stimulus at t only and at t + h only
STIM_WINDOWS_T  = [10, 60, 300, 900]          # moving averages of the stimulus up to t (s)
STIM_WINDOW_H   = 30                          # moving average up to the target time (= TARGET_WINDOW)
TARGET_STIM_LAG = 5
STIM_PCA_PER_STREAM = 5
SHIFT_FRAC      = 0.5

# ---- validation -----------------------------------------------------------
SCHEMES         = ["films", "subjects"]      # add "time" (reliable only up to ~20 min)
TIME_FRACS      = [0.68, 0.70, 0.72]
N_FOLDS         = 5
N_SUBJECT_REPS  = 1
EMBARGO         = 30
VAL_FRAC        = 0.2
MIN_TEST_MOVIES = 5
H_COMMON        = "auto"

# ---- model ----------------------------------------------------------------
RUN_COUNTERFACTUALS = True
RUN_LOFO        = True
N_BOOT          = 1000
LGBM_THREADS    = 4
CATEGORICAL_STATE = True
LGBM_PARAMS     = dict(n_estimators=400, learning_rate=0.05, num_leaves=15, min_child_samples=100,
                       colsample_bytree=0.5, reg_lambda=1.0, class_weight="balanced",
                       force_col_wise=True, verbose=-1)

# %% [markdown]
# ### Load the brain-state space and the stimulus
#
# Same sources as v5, through the loaders in `forecast_lgbm.py` (`load_p1_states`, `load_stimulus_per_second`, `add_covariates`).

# %%
frame, latent_cols = fl.load_p1_states(P1_OUTPUT_ROOT, P1_STATES, version=P1_VERSION, atlas=P1_ATLAS,
                                       window_s=P1_WINDOW_S, cohort=P1_COHORT,
                                       participants_csv=P1_PARTICIPANTS, latent_prefixes=LATENT_PREFIXES)
frame = fl.add_covariates(frame, PARTICIPANTS_TSV)
steps = frame.groupby("uid")["stim_time"].diff().dropna()
assert (steps == 1).all(), f"rows are not consecutive seconds: {steps.value_counts().head()}"
STEP_MIN = 1 / 60
h_to_min = lambda h: h * STEP_MIN
print(f"subjects: {frame['uid'].nunique()} | films: {frame['movie'].nunique()} | latents: {latent_cols}"
      f" | states: {sorted(frame[P1_STATES].unique())}")

stim = fl.load_stimulus_per_second(MOVIES_ROOT)
missing = sorted(set(frame["movie"]) - set(stim["movie"]))
assert not missing, f"films without stimulus: {missing}"
print("stimulus:", stim.shape)

# %% [markdown]
# ### Stimulus streams and the design matrix

# %%
films = fl.build_films(stim, time_col="time_s", n_pca=STIM_PCA_PER_STREAM, shift_frac=SHIFT_FRAC)
design = fl.build_design(frame, films, HORIZONS, P1_STATES, latent_cols, COVARIATES, STATE_LAGS,
                         OCC_WINDOWS, ROLL_WINDOWS, STIM_WINDOWS_T, STIM_WINDOW_H,
                         target_stim_lag=TARGET_STIM_LAG, stim_times=STIM_TIMES,
                         anchor_stride=ANCHOR_STRIDE, target_window=TARGET_WINDOW)
print(f"anchors: {len(design.meta)} | with complete history and stimulus: {design.base_valid.sum()}"
      f" | states: {design.n_states} {design.state_values.tolist()} | target window: {TARGET_WINDOW} s")
for k, (M, c) in design.blocks.items():
    if ":" not in k or k.endswith(":real"):
        print(f"  {k:22s} {M.shape[1]:4d}")
y0 = design.Y[:, 0][np.isfinite(design.Y[:, 0])].astype(int)
print("target state shares:", np.round(np.bincount(y0, minlength=design.n_states) / len(y0), 3).tolist())

# %% [markdown]
# ### Variants
#
# | Variant | Inputs | Role |
# |---|---|---|
# | Copy of current brain state | s(t) | persistence baseline |
# | Autoregressive (state history) | s(t) … s(t−L), covariates | autoregressive baseline |
# | Brain dynamics only | latents + moving averages, state history, occupancy and transitions, covariates | |
# | Stimulus only | raw features + information metrics, covariates | |
# | Brain dynamics + stimulus | all of the above | full model |
# | Brain dynamics + film and elapsed time | brain dynamics + which film + time in the film | counterfactual: no stimulus content |
# | Brain dynamics + time-shifted stimulus | brain dynamics + the same film, circularly shifted | counterfactual: stimulus out of register |
# | Brain dynamics + stimulus of another film | brain dynamics + another film at the same position | counterfactual: wrong film |
# | Full without ⟨family⟩ | full model minus one feature family | leave one family out |
#
# The stimulus enters at time t and, when `STIM_TIMES` contains `"h"`, at the target time t + h.

# %%
variants = fl.default_variants(design, counterfactuals=RUN_COUNTERFACTUALS, lofo=RUN_LOFO,
                               brain_families=BRAIN_FAMILIES, split_stim_times=SPLIT_STIM_TIMES)
for name, blocks in variants.items():
    n = 0 if isinstance(blocks, str) else sum(
        len(design.films.cols[b[5:].split("_")[0]]) * (1 if "_h:" in b else len(STIM_WINDOWS_T))
        if b.startswith("stim_") else design.blocks[b][0].shape[1] for b in blocks)
    print(f"{name:48s} {n:4d} features")

# %% [markdown]
# ### Validation schemes — what each one can show
#
# | Scheme | Test set | What a stimulus gain means |
# |---|---|---|
# | `time` | later moments of the same viewers (forward split, purge + embargo) | the stimulus helps forecast unseen moments of a film the model has partly seen |
# | `subjects` | new viewers, whole sessions, same films | **the stimulus also works as a time stamp**: other viewers of the same moment are in training, so any per-moment stimulus feature lets the model learn the group's average trajectory. A gain here is *stimulus-locked shared dynamics*, not evidence about stimulus content, and the time-shifted / other-film controls are not nulls under this scheme (their mapping is just as consistent across viewers). |
# | `films` | a film never seen in training (leave one film out) | **the stimulus content generalizes**. The film + elapsed time model is uninformative here, so the time-shifted and other-film controls are the relevant nulls. Per-film scores under this scheme are the replication across films asked for in the proposal. |
# | `subjects_time` | new viewers, later moments | optional, strictest within-film test |

# %% [markdown]
# ### Test coverage per horizon, before fitting
#
# A test anchor at t needs its target at t + h. Under the `time` scheme the test block is the last ~30 % of each session, so long horizons are scored on few anchors and few films; under `subjects` every anchor of the held-out viewers is a test anchor. `H_COMMON` (auto: the longest horizon still covering at least `MIN_TEST_MOVIES` films in every split) defines the **common anchors**: test anchors that have a target at every horizon up to it, so that F1 at those horizons is computed on identical rows.

# %%
coverage, H_COMMON_IDX = {}, {}
for scheme in SCHEMES:
    cov = fl.coverage_table(design, scheme, TIME_FRACS, N_FOLDS, N_SUBJECT_REPS, EMBARGO, VAL_FRAC)
    cov.insert(1, "minutes", cov["h"].map(h_to_min).round(1))
    coverage[scheme] = cov
    ok = cov.loc[cov["test_movies_min"] >= MIN_TEST_MOVIES, "h"]
    h_common = (ok.max() if H_COMMON == "auto" else H_COMMON) if len(ok) else None
    H_COMMON_IDX[scheme] = HORIZONS.index(h_common) if h_common in HORIZONS else None
    print(f"[{scheme}] reliable horizons (>= {MIN_TEST_MOVIES} test films): h <= {ok.max() if len(ok) else '-'}"
          f" | common anchors up to h = {h_common}")
    display(cov)
OUT_DIR.mkdir(parents=True, exist_ok=True)
pd.concat(coverage, names=["scheme"]).reset_index(level=0).to_csv(OUT_DIR / "coverage.csv", index=False)

# %% [markdown]
# ### Fit every variant, horizon and split

# %%
fl.warn_if_not_in_slurm_job(f"runs/sbatch_lgbm_{VERSION}.sh")
N_CPUS = fl.available_cpus()
LGBM_PARAMS["n_jobs"] = LGBM_THREADS
N_JOBS = max(1, N_CPUS // LGBM_THREADS)

# every finished task is stored under OUT_DIR/tasks_<config hash>: a job that hits its time limit
# resumes where it stopped when resubmitted; changing any setting starts a fresh folder
RUN_ID, RUN_CONFIG = fl.config_hash(globals(), exclude={"N_CPUS", "N_JOBS", "LGBM_THREADS", "N_BOOT", "INTERACTIVE"})
TASK_DIR = OUT_DIR / f"tasks_{RUN_ID}"
TASK_DIR.mkdir(parents=True, exist_ok=True)
(TASK_DIR / "config.json").write_text(pd.Series(RUN_CONFIG, dtype=object).to_json(indent=1, default_handler=str))
print("run", RUN_ID, "->", TASK_DIR)

tasks = [dict(scheme=s, rep=r, frac=f, seed=sd, fold=k, h_idx=i)
         for s in SCHEMES for (r, f, sd, k) in fl.scheme_runs(s, TIME_FRACS, N_FOLDS, N_SUBJECT_REPS, n_films=len(films.names))
         for i in range(len(HORIZONS))]
print(f"{len(tasks)} tasks x {sum(not isinstance(v, str) for v in variants.values())} fitted variants on {N_JOBS} workers")
t0 = time.perf_counter()
results = Parallel(n_jobs=N_JOBS, backend="loky", verbose=5)(
    delayed(fl.run_cached)(TASK_DIR / f"{t['scheme']}_rep{t['rep']}_frac{t['frac']}_fold{t['fold']}_h{t['h_idx']}.pkl",
                           fl.run_task, design, variants, t["scheme"], t["rep"], t["frac"], t["seed"], t["fold"], t["h_idx"],
                           n_folds=N_FOLDS, embargo=EMBARGO, val_frac=VAL_FRAC,
                           h_common_idx=H_COMMON_IDX[t["scheme"]], params=LGBM_PARAMS,
                           categorical_state=CATEGORICAL_STATE)
    for t in tasks)
print(f"done in {(time.perf_counter() - t0) / 60:.1f} min")

with open(OUT_DIR / "results.pkl", "wb") as fh:
    pickle.dump({"results": results, "horizons": HORIZONS, "variants": variants}, fh)

# %% [markdown]
# ### Macro-F1 and its chance level
#
# Chance is the macro-F1 expected if each viewer's forecasts were independent of the truth, keeping that viewer's frequencies of true and forecast states. With few test anchors only a few states are present, and chance macro-F1 rises with them: compare variants to chance at the same horizon, not across horizons.

# %%
pooled = fl.collect(results)
metrics = fl.metrics_table(pooled)
summary = fl.summarize(metrics)
metrics.to_csv(OUT_DIR / "metrics_all_anchors.csv", index=False)

MAIN = ["Brain dynamics + stimulus", "Brain dynamics only", "Stimulus only",
        "Copy of current brain state", "Copy of dominant recent state", "Autoregressive (state history)",
        "Brain dynamics + stimulus at t only", "Brain dynamics + stimulus at t+h only"]
COLORS = {"Brain dynamics + stimulus": "#3a78b5", "Brain dynamics only": "#e6832b",
          "Stimulus only": "#3c9638", "Copy of current brain state": "#c43b3b",
          "Autoregressive (state history)": "#7b5ea7",
          "Brain dynamics + film and elapsed time": "#555555",
          "Brain dynamics + time-shifted stimulus": "#9fc5e8",
          "Brain dynamics + stimulus of another film": "#b4a7d6",
          "Copy of dominant recent state": "#f08a8a",
          "Brain dynamics + stimulus at t only": "#17becf",
          "Brain dynamics + stimulus at t+h only": "#1f3f8f"}

fig, axes = plt.subplots(1, len(SCHEMES), figsize=(7 * len(SCHEMES), 4.5), squeeze=False)
for ax, scheme in zip(axes[0], SCHEMES):
    cov = coverage[scheme]
    bad = cov.loc[cov["test_movies_min"] < MIN_TEST_MOVIES, "h"]
    fl.plot_f1(ax, summary, scheme, MAIN, COLORS, h_to_min,
               shade_from=bad.min() if len(bad) else None, chance_of="Brain dynamics + stimulus",
               title=f"{scheme}: all test anchors (grey: < {MIN_TEST_MOVIES} test films)")
axes[0, -1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
plt.tight_layout(); save_fig(fig, "f1_vs_horizon_all_anchors")

pivot = summary.pivot_table(index=["scheme", "h"], columns="variant", values="f1").round(3)
display(pivot[[c for c in MAIN if c in pivot.columns]])

# %% [markdown]
# ### Test 1 — is the long-horizon peak an artifact of the test set?
#
# **Common anchors.** The same test anchors at every horizon up to `H_COMMON`. If the curves stay flat on common anchors, a rise on all anchors comes from which anchors remain, not from the horizon.
#
# **Per film.** Macro-F1 of each film's viewers. A real long-horizon gain should replicate across films; a composition artifact appears only in the one or two films that still have test anchors.

# %%
pooled_common = fl.collect(results, which="counts_common")
if pooled_common:
    summary_common = fl.summarize(fl.metrics_table(pooled_common))
    summary_common.to_csv(OUT_DIR / "summary_common_anchors.csv", index=False)
    fig, axes = plt.subplots(1, len(SCHEMES), figsize=(7 * len(SCHEMES), 4.5), squeeze=False)
    for ax, scheme in zip(axes[0], SCHEMES):
        fl.plot_f1(ax, summary_common, scheme, MAIN, COLORS, h_to_min,
                   chance_of="Brain dynamics + stimulus",
                   title=f"{scheme}: common anchors (identical rows up to h = {HORIZONS[H_COMMON_IDX[scheme]] if H_COMMON_IDX[scheme] is not None else '-'})")
    axes[0, -1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    plt.tight_layout(); save_fig(fig, "f1_vs_horizon_common_anchors")

# %%
per_film = fl.per_film_table(pooled, design)
per_film.to_csv(OUT_DIR / "per_film.csv", index=False)
for scheme in SCHEMES:
    d = per_film[(per_film["scheme"] == scheme)]
    gain = (d[d["variant"] == "Brain dynamics + stimulus"].set_index(["movie", "h"])["f1"]
            - d[d["variant"] == "Brain dynamics only"].set_index(["movie", "h"])["f1"]).unstack("h")
    n = d[d["variant"] == "Brain dynamics only"].set_index(["movie", "h"])["n_test"].unstack("h")
    fig, ax = plt.subplots(figsize=(12, 3.8))
    im = ax.imshow(gain.to_numpy(), cmap="RdBu_r", vmin=-0.3, vmax=0.3, aspect="auto")
    ax.set_yticks(range(len(gain.index)), gain.index)
    ax.set_xticks(range(len(gain.columns)), [f"{h_to_min(h):.0f}" for h in gain.columns])
    for (i, j), v in np.ndenumerate(n.reindex_like(gain).to_numpy()):
        if np.isfinite(v):
            ax.text(j, i, int(v), ha="center", va="center", fontsize=6, color="0.2")
    ax.set_xlabel("Forecast horizon (minutes)")
    ax.set_title(f"{scheme}: F1 gain from adding the stimulus, per film (numbers = test anchors)", fontsize=10)
    plt.colorbar(im, ax=ax, label="Δ macro-F1"); plt.tight_layout(); save_fig(fig, f"stimulus_gain_per_film_{scheme}")

# %% [markdown]
# ### Test 2 — does the stimulus add information, and is it specific?
#
# Paired bootstrap over test viewers (the same resampled viewers for both variants, averaged over splits): Δ macro-F1 with a 95 % interval and the share of draws ≤ 0.
#
# * **Brain dynamics + stimulus vs Brain dynamics only**: does the stimulus add anything?
# * **vs film and elapsed time**: is the gain more than knowing where in which film the viewer is?
# * **vs time-shifted stimulus / stimulus of another film**: is the gain tied to the right moment of the right film?
# * **Brain dynamics only vs Copy of current brain state**, and **vs Autoregressive**: do the latents and dynamics beat the state history?

# %%
PAIRS = [("Brain dynamics + stimulus", "Brain dynamics only"),
         ("Brain dynamics + stimulus at t only", "Brain dynamics only"),
         ("Brain dynamics + stimulus at t+h only", "Brain dynamics only"),
         ("Brain dynamics only", "Copy of dominant recent state"),
         ("Brain dynamics + stimulus", "Brain dynamics + film and elapsed time"),
         ("Brain dynamics + stimulus", "Brain dynamics + time-shifted stimulus"),
         ("Brain dynamics + stimulus", "Brain dynamics + stimulus of another film"),
         ("Brain dynamics only", "Copy of current brain state"),
         ("Brain dynamics only", "Autoregressive (state history)")]
PAIRS = [(a, b) for a, b in PAIRS if a in variants and b in variants]

deltas = []
for scheme in SCHEMES:
    for a, b in PAIRS:
        d = fl.bootstrap_delta(pooled, scheme, a, b, n_boot=N_BOOT)
        d.insert(0, "comparison", f"{a}  −  {b}"); d.insert(0, "scheme", scheme)
        deltas.append(d)
deltas = pd.concat(deltas, ignore_index=True)
deltas["minutes"] = deltas["h"].map(h_to_min).round(1)
deltas.to_csv(OUT_DIR / "bootstrap_deltas.csv", index=False)

fig, axes = plt.subplots(len(SCHEMES), len(PAIRS), figsize=(3.2 * len(PAIRS), 3 * len(SCHEMES)),
                         squeeze=False, sharey=True)
for i, scheme in enumerate(SCHEMES):
    for j, (a, b) in enumerate(PAIRS):
        d = deltas[(deltas["scheme"] == scheme) & (deltas["comparison"] == f"{a}  −  {b}")]
        fl.plot_delta(axes[i, j], d, h_to_min, COLORS.get(b, "#333333"), b)
        axes[i, j].set_title(f"{scheme}\n{a.replace('Brain dynamics', 'BD')} − {b.replace('Brain dynamics', 'BD')}", fontsize=8)
plt.tight_layout(); save_fig(fig, "paired_bootstrap_deltas")
display(deltas.pivot_table(index=["scheme", "minutes"], columns="comparison", values="delta").round(3))

# %% [markdown]
# ### Test 3 — which feature families carry the forecast (leave one family out)
#
# Loss in macro-F1 when one family is removed from the full model (positive = the family helps).

# %%
if RUN_LOFO:
    full = summary[summary["variant"] == "Brain dynamics + stimulus"].set_index(["scheme", "h"])["f1"]
    lofo = summary[summary["variant"].str.startswith("Full without")].copy()
    lofo["loss"] = full.reindex(pd.MultiIndex.from_frame(lofo[["scheme", "h"]])).to_numpy() - lofo["f1"].to_numpy()
    lofo["family"] = lofo["variant"].str.replace("Full without ", "", regex=False)
    lofo["minutes"] = lofo["h"].map(h_to_min).round(1)
    lofo.to_csv(OUT_DIR / "leave_one_family_out.csv", index=False)
    display(lofo.pivot_table(index=["scheme", "minutes"], columns="family", values="loss").round(3))
