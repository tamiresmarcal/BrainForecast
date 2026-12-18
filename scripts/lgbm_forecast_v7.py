#!/usr/bin/env python3
# GENERATED from notebooks/6-Forecast-LightGMB-v7.ipynb by scripts/export_notebooks.py -- edit the notebook, then re-export.
# Run through SLURM: sbatch runs/sbatch_lgbm_v7.sh

# %% [markdown]
# # Brain-state forecast with LightGBM — v7 (forecast the occupancy of the states)
#
# v6 forecast the **dominant** state over a 30-s window. Its results and the state diagnostic (`figures/states_diagnostic/`) showed:
#
# | v6 finding | v7 change |
# |---|---|
# | ~82 % of target windows were dominated by s2 or s5; macro-F1 averaged 8 classes and threw away how much of the window each state took | target = **occupancy vector**: the share of each of the 8 states over `[t+h, t+h+W−1]` (W = `TARGET_WINDOW`), forecast as a probability vector (one LightGBM per state, cross-entropy on shares, renormalised) |
# | Every model ≈ chance; the "copy dominant state" baseline was as good as any model | baselines: **climatology** (training mean occupancy), **copy of recent occupancy** (the last W s), **copy of long-run occupancy** (the last `LONG_WINDOW` s, the viewer's trait) |
# | Macro-F1 + within-subject chance is hard to read near chance | metric: **Brier skill score vs climatology** = 1 − SSE(model)/SSE(climatology), per state and pooled; > 0 means better than the population mean |
# | The stimulus gain came from the stimulus at t + h (encoding), not at t | kept: stimulus at t only / at t + h only, and the shifted / other-film / film-time controls |
#
# Validation schemes, splits, embargo and the common anchors are v6's (`forecast_lgbm.py`).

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
INTERACTIVE = "ipykernel" in sys.modules          # notebook, or `python scripts/lgbm_forecast_v7.py`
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
VERSION = "v7"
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
OUT_DIR = Path(os.environ.get("BRAINFORECAST_OUT", REPO / "outputs" / "forecast_lgbm_v7"))   # tables, results
FIG_DIR = Path(os.environ.get("BRAINFORECAST_FIGS", REPO / "figures" / "lgbm_v7"))           # figures of this model

# ---- target -----------------------------------------------------------------
TARGET_WINDOW   = 60                          # s: target = share of each state over [t+h, t+h+59]
LONG_WINDOW     = 600                         # s: "copy of long-run occupancy" baseline (the viewer's recent trait)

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
STIM_WINDOW_H   = 60                          # moving average up to the target time (= TARGET_WINDOW)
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
RUN_LOFO        = False                       # not implemented for the occupancy target
N_BOOT          = 1000
LGBM_THREADS    = 4
CATEGORICAL_STATE = True
LGBM_PARAMS     = dict(n_estimators=400, learning_rate=0.05, num_leaves=15, min_child_samples=100,
                       colsample_bytree=0.5, reg_lambda=1.0, force_col_wise=True, verbose=-1)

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
design = fl.add_occupancy_target(design, frame, P1_STATES, long_window=LONG_WINDOW)
Y0 = design.Yocc[:, 0]
print("mean target occupancy:", np.round(np.nanmean(Y0, axis=0), 3).tolist())
print("SD of target occupancy across anchors:", np.round(np.nanstd(Y0, axis=0), 3).tolist())

# %% [markdown]
# ### Variants
#
# | Variant | Forecast | Role |
# |---|---|---|
# | Climatology | mean occupancy of the training anchors | reference of the skill score |
# | Copy of recent occupancy | occupancy over [t−W+1, t] | persistence baseline |
# | Copy of long-run occupancy | occupancy over the last `LONG_WINDOW` s | viewer-trait baseline |
# | Brain dynamics only / Stimulus only / Brain dynamics + stimulus | LightGBM | |
# | … + stimulus at t only / at t + h only | LightGBM | forecast vs encoding |
# | … + film and elapsed time / time-shifted stimulus / stimulus of another film | LightGBM | controls |

# %%
variants = fl.occupancy_variants(design, counterfactuals=RUN_COUNTERFACTUALS, brain_families=BRAIN_FAMILIES)
for name, blocks in variants.items():
    print(f"{name:48s} {'baseline' if isinstance(blocks, str) else blocks}")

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
                           fl.run_task_occ, design, variants, t["scheme"], t["rep"], t["frac"], t["seed"], t["fold"], t["h_idx"],
                           n_folds=N_FOLDS, embargo=EMBARGO, val_frac=VAL_FRAC,
                           h_common_idx=H_COMMON_IDX[t["scheme"]], params=LGBM_PARAMS,
                           categorical_state=CATEGORICAL_STATE)
    for t in tasks)
print(f"done in {(time.perf_counter() - t0) / 60:.1f} min")

with open(OUT_DIR / "results.pkl", "wb") as fh:
    pickle.dump({"results": results, "horizons": HORIZONS, "variants": variants, "target": "occupancy"}, fh)

# %% [markdown]
# ### Skill vs horizon
#
# Brier skill score vs climatology (pooled over the 8 states; mean over splits, band = SD over splits). 0 = no better than forecasting the population's mean occupancy.

# %%
pooled = fl.collect_occ(results)
metrics = fl.occ_metrics_table(pooled)
summary = fl.occ_summarize(metrics)
metrics.to_csv(OUT_DIR / "metrics_all_anchors.csv", index=False)
summary.to_csv(OUT_DIR / "summary_all_anchors.csv", index=False)

MAIN = ["Brain dynamics + stimulus", "Brain dynamics only", "Stimulus only",
        "Copy of recent occupancy", "Copy of long-run occupancy",
        "Brain dynamics + stimulus at t only", "Brain dynamics + stimulus at t+h only"]
COLORS = {"Brain dynamics + stimulus": "#3a78b5", "Brain dynamics only": "#e6832b",
          "Stimulus only": "#3c9638", "Copy of recent occupancy": "#c43b3b",
          "Copy of long-run occupancy": "#f08a8a", "Climatology": "#333333",
          "Brain dynamics + film and elapsed time": "#555555",
          "Brain dynamics + time-shifted stimulus": "#9fc5e8",
          "Brain dynamics + stimulus of another film": "#b4a7d6",
          "Brain dynamics + stimulus at t only": "#17becf",
          "Brain dynamics + stimulus at t+h only": "#1f3f8f"}


def plot_skill(ax, summ, scheme, names, title):
    s = summ[summ["scheme"] == scheme]
    for v in names:
        d = s[s["variant"] == v].sort_values("h")
        if d.empty:
            continue
        x = d["h"].map(h_to_min).to_numpy()
        ax.plot(x, d["skill"], color=COLORS.get(v), label=v, lw=1.8, marker="o", ms=3)
        sd = d["skill_sd"].fillna(0).to_numpy()
        ax.fill_between(x, d["skill"] - sd, d["skill"] + sd, color=COLORS.get(v), alpha=0.15, lw=0)
    ax.axhline(0, color="0.3", lw=0.8, ls=":")
    ax.set_xscale("log"); ax.set_xlabel("Forecast horizon (minutes, log)")
    ax.set_ylabel("Brier skill vs climatology"); ax.set_ylim(-0.6, 0.4)
    ax.grid(True, ls="--", alpha=0.4); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title, fontsize=10)


fig, axes = plt.subplots(1, len(SCHEMES), figsize=(7 * len(SCHEMES), 4.5), squeeze=False)
for ax, scheme in zip(axes[0], SCHEMES):
    plot_skill(ax, summary, scheme, MAIN, f"{scheme}: all test anchors")
axes[0, -1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
plt.tight_layout(); save_fig(fig, "skill_vs_horizon_all_anchors")
display(summary.pivot_table(index=["scheme", "h"], columns="variant", values="skill").round(3))

pooled_common = fl.collect_occ(results, which="err_common")
if pooled_common:
    summary_common = fl.occ_summarize(fl.occ_metrics_table(pooled_common))
    summary_common.to_csv(OUT_DIR / "summary_common_anchors.csv", index=False)
    fig, axes = plt.subplots(1, len(SCHEMES), figsize=(7 * len(SCHEMES), 4.5), squeeze=False)
    for ax, scheme in zip(axes[0], SCHEMES):
        plot_skill(ax, summary_common, scheme, MAIN, f"{scheme}: common anchors")
    axes[0, -1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    plt.tight_layout(); save_fig(fig, "skill_vs_horizon_common_anchors")

# %% [markdown]
# ### Skill per state
#
# Which states' occupancy is forecastable (full model, and copy of recent occupancy).

# %%
state_cols = [c for c in summary.columns if c[len("skill_s"):].isdigit() and c.startswith("skill_s")]
fig, axes = plt.subplots(len(SCHEMES), 2, figsize=(12, 3.6 * len(SCHEMES)), squeeze=False)
for i, scheme in enumerate(SCHEMES):
    for j, v in enumerate(["Brain dynamics + stimulus", "Copy of recent occupancy"]):
        d = summary[(summary["scheme"] == scheme) & (summary["variant"] == v)].sort_values("h")
        M = d[state_cols].to_numpy().T
        ax = axes[i, j]
        im = ax.imshow(M, cmap="RdBu_r", vmin=-0.3, vmax=0.3, aspect="auto")
        ax.set_yticks(range(len(state_cols)), [f"s{design.state_values[k]}" for k in range(len(state_cols))])
        ax.set_xticks(range(len(d)), [f"{h_to_min(h):.1f}" for h in d["h"]], fontsize=7)
        for (a, b), val in np.ndenumerate(M):
            ax.text(b, a, f"{val:.2f}", ha="center", va="center", fontsize=6)
        ax.set_xlabel("Forecast horizon (minutes)"); ax.set_title(f"{scheme}: {v}", fontsize=10)
        plt.colorbar(im, ax=ax, label="skill vs climatology")
plt.tight_layout(); save_fig(fig, "skill_per_state")

# %% [markdown]
# ### Per film
#
# Skill gain from adding the stimulus (Brain dynamics + stimulus − Brain dynamics only) for each film's viewers.

# %%
per_film = fl.occ_per_film_table(pooled, design)
per_film.to_csv(OUT_DIR / "per_film.csv", index=False)
for scheme in SCHEMES:
    d = per_film[per_film["scheme"] == scheme]
    gain = (d[d["variant"] == "Brain dynamics + stimulus"].set_index(["movie", "h"])["skill"]
            - d[d["variant"] == "Brain dynamics only"].set_index(["movie", "h"])["skill"]).unstack("h")
    fig, ax = plt.subplots(figsize=(12, 3.8))
    im = ax.imshow(gain.to_numpy(), cmap="RdBu_r", vmin=-0.1, vmax=0.1, aspect="auto")
    ax.set_yticks(range(len(gain.index)), gain.index)
    ax.set_xticks(range(len(gain.columns)), [f"{h_to_min(h):.1f}" for h in gain.columns])
    for (i, j), v in np.ndenumerate(gain.to_numpy()):
        if np.isfinite(v):
            ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=6)
    ax.set_xlabel("Forecast horizon (minutes)")
    ax.set_title(f"{scheme}: skill gain from adding the stimulus, per film", fontsize=10)
    plt.colorbar(im, ax=ax, label="Δ skill"); plt.tight_layout(); save_fig(fig, f"stimulus_gain_per_film_{scheme}")

# %% [markdown]
# ### Paired bootstrap
#
# Δ skill (95 % interval over resampled test viewers, same draw for both variants and the climatology).

# %%
PAIRS = [("Brain dynamics + stimulus", "Brain dynamics only"),
         ("Brain dynamics + stimulus at t only", "Brain dynamics only"),
         ("Brain dynamics + stimulus at t+h only", "Brain dynamics only"),
         ("Brain dynamics only", "Copy of recent occupancy"),
         ("Brain dynamics only", "Copy of long-run occupancy"),
         ("Brain dynamics + stimulus", "Brain dynamics + film and elapsed time"),
         ("Brain dynamics + stimulus", "Brain dynamics + time-shifted stimulus"),
         ("Brain dynamics + stimulus", "Brain dynamics + stimulus of another film")]
PAIRS = [(a, b) for a, b in PAIRS if a in variants and b in variants]
deltas = []
for scheme in SCHEMES:
    for a, b in PAIRS:
        d = fl.occ_bootstrap_delta(pooled, scheme, a, b, n_boot=N_BOOT)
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
        axes[i, j].set_xscale("log"); axes[i, j].set_ylabel("Δ skill (95 % CI)")
        axes[i, j].set_title(f"{scheme}\n{a.replace('Brain dynamics', 'BD')} − {b.replace('Brain dynamics', 'BD')}", fontsize=8)
plt.tight_layout(); save_fig(fig, "paired_bootstrap_deltas")
display(deltas.pivot_table(index=["scheme", "minutes"], columns="comparison", values="delta").round(3))

# %% [markdown]
# ### Text summary
#
# `FIG_DIR/results_summary.md`: skill tables (all and common anchors), per-state skill of the full model, bootstrap with `*` (95 % CI above 0) / `−` (below 0), and per-film gain.

# %%
def _md(df):
    df = df.copy()
    df.columns = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(["index"] + list(df.columns)) + " |", "|" + "---|" * (len(df.columns) + 1)]
    for i, r in df.iterrows():
        lines.append("| " + " | ".join([str(i)] + [x if isinstance(x, str) else f"{x:.3f}" for x in r]) + " |")
    return "\n".join(lines)


SHORT = {"Brain dynamics + stimulus": "BD+stim", "Brain dynamics only": "BD", "Stimulus only": "stim",
         "Climatology": "clim", "Copy of recent occupancy": "copy recent", "Copy of long-run occupancy": "copy long",
         "Brain dynamics + stimulus at t only": "BD+stim(t)", "Brain dynamics + stimulus at t+h only": "BD+stim(t+h)",
         "Brain dynamics + film and elapsed time": "BD+film/time", "Brain dynamics + time-shifted stimulus": "BD+shifted stim",
         "Brain dynamics + stimulus of another film": "BD+other film"}
sh = lambda s: " − ".join(SHORT.get(x.strip(), x.strip()) for x in s.split("  −  "))
md = [f"# v7 results: occupancy forecast (W = {TARGET_WINDOW} s)", "",
      "Brier skill vs climatology (> 0 = better than the training mean occupancy). Columns = horizon in minutes.", ""]
for title, summ in [("1. Skill, all test anchors", summary)] + (
        [("2. Skill, common anchors", summary_common)] if pooled_common else []):
    md += [f"## {title}", ""]
    for scheme in SCHEMES:
        p = summ[summ["scheme"] == scheme].pivot_table(index="variant", columns="h", values="skill")
        p.columns = [f"{h_to_min(h):g}" for h in p.columns]
        p.index = [SHORT.get(i, i) for i in p.index]
        md += [f"**{scheme}**", "", _md(p), ""]
md += ["## 3. Skill per state (BD+stim)", ""]
for scheme in SCHEMES:
    d = summary[(summary["scheme"] == scheme) & (summary["variant"] == "Brain dynamics + stimulus")].set_index("h")[state_cols].T
    d.columns = [f"{h_to_min(h):g}" for h in d.columns]
    d.index = [f"s{design.state_values[int(c[7:])]}" for c in d.index]
    md += [f"**{scheme}**", "", _md(d), ""]
md += ["## 4. Paired bootstrap Δ skill (`*` CI above 0, `−` below 0)", ""]
for scheme in SCHEMES:
    d = deltas[deltas["scheme"] == scheme].copy()
    d["cell"] = [f"{x:+.3f}" + ("*" if lo > 0 else "−" if hi < 0 else "") for x, lo, hi in zip(d["delta"], d["lo"], d["hi"])]
    p = d.pivot_table(index="comparison", columns="minutes", values="cell", aggfunc="first")
    p.index = [sh(i) for i in p.index]
    p.columns = [f"{c:g}" for c in p.columns]
    md += [f"**{scheme}**", "", _md(p), ""]
md += ["## 5. Per film: skill gain BD+stim − BD", ""]
for scheme in SCHEMES:
    d = per_film[per_film["scheme"] == scheme]
    g = (d[d["variant"] == "Brain dynamics + stimulus"].set_index(["movie", "h"])["skill"]
         - d[d["variant"] == "Brain dynamics only"].set_index(["movie", "h"])["skill"]).unstack("h")
    g.columns = [f"{h_to_min(h):g}" for h in g.columns]
    md += [f"**{scheme}**", "", _md(g), ""]
FIG_DIR.mkdir(parents=True, exist_ok=True)
(FIG_DIR / "results_summary.md").write_text("\n".join(md))
print("summary:", FIG_DIR / "results_summary.md")
