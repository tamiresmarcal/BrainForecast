#!/usr/bin/env python3
# GENERATED from notebooks/6-Forecast-LightGMB-v4.ipynb by scripts/export_notebooks.py -- edit the notebook, then re-export.
# Run through SLURM: sbatch runs/sbatch_lgbm_v4.sh

# %% [markdown]
# # Brain-state forecast with LightGBM — v4 (Project 3 design, earlier brain states)
#
# Aligned with Project 3 of the thesis proposal (*Forecasting Naturalistic Brain Dynamics from Previous Dynamics and the Stimulus*), on the earlier brain-state definition: thresholds on PCs of 300-s dFC windows (`ThresholdCluster_pca3_8`), NNDb only. v5 runs the same analysis in the brain-state space of Project 1.
#
# **What changed from v3**
#
# | | v3 | v4 |
# |---|---|---|
# | Brain dynamics | UMAP latents + moving averages, state history | + **occupancy** and **switch rate** over the history window, **dwell time**, **transition probabilities** p(j \| s(t)) from the viewer's own past |
# | Stimulus | 11 information metrics at t | **raw features** of every stream (PCA per stream) + **all information metrics** (surprise, uncertainty, interaction × 12 streams + combined), at t **and at the target time t + h** |
# | Covariates | none | **age and sex** |
# | Validation | forward split within each viewer | forward split (`time`) **and held-out participants** (`subjects`, 5 folds balanced by film); `subjects_time` (both) available |
# | Baselines | persistence | persistence + **autoregressive** model on the state history |
# | Controls | — | **counterfactual stimulus** (another film; same film time-shifted) and a **film + elapsed time** model |
# | Interpretation | — | **leave one feature family out** |
# | Statistics | mean ± SD over splits | **chance level** of macro-F1, **paired bootstrap** over viewers of every comparison, **common anchors** and **per-film** scores to test the long-horizon peak |
#
# Kept from v3: s(t) known at t; purge + embargo between train and test; early stopping on the last 20 % in time (or on 20 % of the training viewers under `subjects`).
#
# Not yet: network-level targets (regression), the Temporal Fusion Transformer, the noise ceiling, other cohorts (no stimulus embedding outside NNDb for now).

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
INTERACTIVE = "ipykernel" in sys.modules          # notebook, or `python scripts/lgbm_forecast_v4.py`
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
VERSION = "v4"
# ---- data ---------------------------------------------------------------
BASE = os.environ.get("BRAINFORECAST_INPUTS",
                      "/home/tamires/projects/rpp-aevans-ab/tamires/BrainForecast/inputs")
PARTICIPANTS_TSV = os.environ.get("BRAINFORECAST_PARTICIPANTS",
                                  "/home/tamires/projects/rpp-aevans-ab/tamires/cohorts/ds002837/participants.tsv")
OUT_DIR = Path(os.environ.get("BRAINFORECAST_OUT", REPO / "outputs" / "forecast_lgbm_v4"))   # tables, results
FIG_DIR = Path(os.environ.get("BRAINFORECAST_FIGS", REPO / "figures" / "lgbm_v4"))           # figures of this model

TARGET          = "ThresholdCluster_pca3_8"   # earlier brain-state definition (8 states)
LATENT_PREFIXES = ["umap"]                    # functional latents; add "pca" for the PCs the states are cut on
COVARIATES      = ["age", "sex_male"]

# ---- time grid: one row = one 300-s dFC window, starts alternate +100/+200 s (mean 150 s)
HORIZONS        = list(range(1, 19))          # rows ahead (2.5 ... 45 min)
STATE_LAGS      = list(range(0, 11))          # s(t), s(t-1) ... s(t-10)
OCC_WINDOWS     = [10]                        # occupancy / switch rate over the last 10 rows (~25 min)
ROLL_WINDOWS    = [10]                        # moving mean / SD of the latents
ANCHOR_STRIDE   = 1

# ---- stimulus -------------------------------------------------------------
STIM_TIMES      = ("t", "h")                  # stimulus at t and at the target time t + h
STIM_WINDOWS_T  = [1]                         # rows averaged up to t (1 = the current 300-s window)
STIM_WINDOW_H   = 1                           # rows averaged up to the target time
TARGET_STIM_LAG = 0                           # HRF shift in rows (4-6 s is sub-resolution here)
STIM_PCA_PER_STREAM = 10
SHIFT_FRAC      = 0.5                         # time-shifted control: half a film

# ---- validation -----------------------------------------------------------
SCHEMES         = ["time", "subjects", "films"]   # also "subjects_time"; see the Validation note
TIME_FRACS      = [0.68, 0.70, 0.72]          # forward split points (time, subjects_time)
N_FOLDS         = 5                           # held-out participants, balanced by film
N_SUBJECT_REPS  = 1                           # repeats of the subject folds
EMBARGO         = 1                           # rows between the last training target and the first test row
VAL_FRAC        = 0.2
MIN_TEST_MOVIES = 5
H_COMMON        = "auto"                      # or a horizon (rows)

RUN_COUNTERFACTUALS = True
RUN_LOFO        = True
N_BOOT          = 1000
LGBM_THREADS    = 4
LGBM_PARAMS     = dict(n_estimators=300, learning_rate=0.05, num_leaves=31,
                       force_col_wise=True, verbose=-1)

# %% [markdown]
# ### Load

# %%
brain = pd.read_parquet(f"{BASE}/brain_observed_dynamic_per_interval.parquet")
stimuli = pd.read_parquet(f"{BASE}/known_stimuli_per_interval.parquet")
participants = pd.read_csv(PARTICIPANTS_TSV, sep="\t")

participants = participants.copy()
participants["sub"] = range(1, len(participants) + 1)          # same mapping as v2/v3
participants["sex_male"] = (participants["sex"].astype(str).str.upper() == "M").astype(float)
brain = brain.merge(participants[["sub", "task", "age", "sex_male"]].rename(columns={"task": "movie"}),
                    on="sub", how="left", suffixes=("", "_p"))
if "movie_p" in brain.columns:
    brain["movie"] = brain["movie"].fillna(brain.pop("movie_p"))
brain["uid"] = (brain["cohort"].astype(str) if "cohort" in brain.columns else "ds002837") + "/" + brain["sub"].astype(str)

latent_cols = [c for c in brain.columns if any(str(c).startswith(p) for p in LATENT_PREFIXES)]
frame = brain[["uid", "movie", "time_s", TARGET, *latent_cols, *COVARIATES]].rename(columns={"time_s": "stim_time"})
print("brain:", brain.shape, "| subjects:", frame["uid"].nunique(), "| films:", frame["movie"].nunique())
print("latents:", latent_cols)
print("stimulus:", stimuli.shape)

STEP_MIN = frame.sort_values(["uid", "stim_time"]).groupby("uid")["stim_time"].diff().mean() / 60
h_to_min = lambda h: h * STEP_MIN
print(f"mean step = {STEP_MIN:.2f} min")

# %% [markdown]
# ### Stimulus streams and the design matrix

# %%
films = fl.build_films(stimuli, time_col="time_s", n_pca=STIM_PCA_PER_STREAM, shift_frac=SHIFT_FRAC)
print(f"raw stimulus features: {len(films.cols['raw'])} | information metrics: {len(films.cols['info'])}")
print("'other film' control:", {films.names[i]: films.names[j] for i, j in enumerate(films.other)})

design = fl.build_design(frame, films, HORIZONS, TARGET, latent_cols, COVARIATES, STATE_LAGS,
                         OCC_WINDOWS, ROLL_WINDOWS, STIM_WINDOWS_T, STIM_WINDOW_H,
                         target_stim_lag=TARGET_STIM_LAG, stim_times=STIM_TIMES,
                         anchor_stride=ANCHOR_STRIDE)
print(f"anchors: {len(design.meta)} | with complete history and stimulus: {design.base_valid.sum()}"
      f" | states: {design.n_states} {design.state_values.tolist()}")
for k, (M, c) in design.blocks.items():
    if ":" not in k or k.endswith(":real"):
        print(f"  {k:22s} {M.shape[1]:4d}")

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
variants = fl.default_variants(design, counterfactuals=RUN_COUNTERFACTUALS, lofo=RUN_LOFO)
for name, blocks in variants.items():
    n = 0 if blocks == fl.PERSISTENCE else sum(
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
print(f"{len(tasks)} tasks x {sum(v != fl.PERSISTENCE for v in variants.values())} fitted variants on {N_JOBS} workers")
t0 = time.perf_counter()
results = Parallel(n_jobs=N_JOBS, backend="loky", verbose=5)(
    delayed(fl.run_cached)(TASK_DIR / f"{t['scheme']}_rep{t['rep']}_frac{t['frac']}_fold{t['fold']}_h{t['h_idx']}.pkl",
                           fl.run_task, design, variants, t["scheme"], t["rep"], t["frac"], t["seed"], t["fold"], t["h_idx"],
                           n_folds=N_FOLDS, embargo=EMBARGO, val_frac=VAL_FRAC,
                           h_common_idx=H_COMMON_IDX[t["scheme"]], params=LGBM_PARAMS)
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
        "Copy of current brain state", "Autoregressive (state history)"]
COLORS = {"Brain dynamics + stimulus": "#3a78b5", "Brain dynamics only": "#e6832b",
          "Stimulus only": "#3c9638", "Copy of current brain state": "#c43b3b",
          "Autoregressive (state history)": "#7b5ea7",
          "Brain dynamics + film and elapsed time": "#555555",
          "Brain dynamics + time-shifted stimulus": "#9fc5e8",
          "Brain dynamics + stimulus of another film": "#b4a7d6"}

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
