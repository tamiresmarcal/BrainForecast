"""Shared machinery for the LightGBM brain-state forecasts of Project 3.

Used by notebooks/6-Forecast-LightGMB-v4.ipynb (earlier dFC brain states, per-interval grid)
and notebooks/6-Forecast-LightGMB-v5.ipynb (brain-state space of Project 1, per-TR grid).

Conventions
-----------
* A subject's session is a series of ROWS on a regular grid (v4: one dFC window per row,
  mean step 150 s; v5: one TR per row, 1 s). Horizons, lags, rolling windows and the
  embargo are all counted in rows.
* `tick` is a row's position on its film's stimulus grid. Stimulus features are read by
  tick, so the counterfactual controls (time-shifted stimulus, stimulus of another film)
  only change which tick / film is read.
* Every feature of an anchor at time t is known at t. The stimulus at the target time
  t + h is also allowed (`stim_times` contains "h"): the film is fixed before scanning.
* Metrics are kept as per-subject confusion matrices, so macro-F1, its chance level,
  per-film scores and subject bootstraps are all computed afterwards without refitting.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

STREAMS = ["L1", "L2", "L3", "L4", "semantic", "narrative", "audio_mel", "audio_spec",
           "audio_onset", "emotion", "faces", "motion"]
INFO_PREFIXES = ("mov_surprise_", "mov_uncertainty_", "mov_interaction_")
SCALAR_RAW = ["mov_scene_cut", "mov_n_faces_mean", "mov_n_faces_std",
              "mov_face_coverage_mean", "mov_face_coverage_std"]
_EMB = re.compile(r"^mov_(.+)_(\d{4})$")

PERSISTENCE = "persistence"              # forecast = s(t)
PERSISTENCE_MODE = "persistence_mode"    # forecast = dominant state over the last target_window rows
BRAIN_FAMILIES = ("lat", "hist", "dyn")


# =============================================================================== running
def available_cpus():
    """CPUs this process may use: the SLURM allocation, else the CPU affinity mask."""
    if os.environ.get("SLURM_CPUS_PER_TASK"):
        return int(os.environ["SLURM_CPUS_PER_TASK"])
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # macOS
        return os.cpu_count() or 1


def warn_if_not_in_slurm_job(sbatch_file):
    if "SLURM_JOB_ID" not in os.environ:
        print(f"WARNING: not inside a SLURM job. On a login node the per-user process limit kills the "
              f"parallel workers; submit `sbatch {sbatch_file}` instead.", flush=True)


def config_hash(namespace, exclude=()):
    """Short hash of the UPPER_CASE settings of a notebook / script (paths included)."""
    cfg = {k: v for k, v in namespace.items()
           if k.isupper() and not k.startswith("_") and k not in exclude
           and isinstance(v, (int, float, str, bool, list, tuple, dict, Path, type(None)))}
    blob = json.dumps(cfg, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:10], cfg


def run_cached(path, fn, *args, **kwargs):
    """fn(*args, **kwargs), stored at `path`; read back instead of recomputed if present.

    Lets a job that hit its time limit resume: resubmit and the finished tasks are skipped.
    """
    path = Path(path)
    if path.exists():
        with open(path, "rb") as fh:
            return pickle.load(fh)
    out = fn(*args, **kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as fh:
        pickle.dump(out, fh)
    os.replace(tmp, path)
    return out


# =============================================================================== loading
def load_p1_states(output_root, states_col, *, version="v0", atlas="yeo7", window_s=-1,
                   cohort="ds002837", participants_csv=None, latent_prefixes=("umap",)):
    """Brain-state space of Project 1 (DecomposingfMRI), one row per TR.

    Reads <output_root>/modelling/version=<v>/unsupervised_model/latents/atlas=<a>/
    window_s=<w>/cohort=<c>/task=<film>/data.parquet, restores partition keys missing from a
    file, drops subjects flagged `excluded` in DecomposingfMRI's participants file.
    Returns (frame [uid, sub, movie, stim_time, <states_col>, latents...], latent column names).
    """
    lat_dir = (Path(output_root) / "modelling" / f"version={version}" / "unsupervised_model"
               / "latents" / f"atlas={atlas}" / f"window_s={window_s}" / f"cohort={cohort}")
    files = sorted(lat_dir.glob("task=*/data.parquet"))
    assert files, f"no latents under {lat_dir}"
    parts = []
    for f in files:
        d = pd.read_parquet(f)
        if "task" not in d.columns:
            d["task"] = f.parent.name.split("=", 1)[1]
        if "cohort" not in d.columns:
            d["cohort"] = cohort
        parts.append(d)
    lat = pd.concat(parts, ignore_index=True)
    assert states_col in lat.columns, f"{states_col} not in the latents"
    latent_cols = [c for c in lat.columns if any(str(c).startswith(p) for p in latent_prefixes)]
    time_col = "stimulus_start_s" if "stimulus_start_s" in lat.columns else "start_s"
    lat["sub"] = lat["sub"].astype(str)
    if participants_csv is not None and Path(participants_csv).exists():
        pq = pd.read_csv(participants_csv)
        excluded = set(pq.loc[pq["excluded"].astype(str).str.lower() == "true", "sub"].astype(str))
        lat = lat[~lat["sub"].isin(excluded)]
    lat["uid"] = lat["cohort"].astype(str) + "/" + lat["sub"]
    lat["movie"] = lat["task"].astype(str)
    lat["stim_time"] = lat[time_col].round().astype(int)
    frame = (lat[["uid", "sub", "movie", "stim_time", states_col, *latent_cols]]
             .sort_values(["uid", "stim_time"]).reset_index(drop=True))
    return frame, latent_cols


def load_stimulus_per_second(movies_root):
    """Raw features + information metrics of every stream, one row per second of each film
    (DecomposingMovies outputs), columns prefixed `mov_`, plus `movie` and `time_s`."""
    movies_root = Path(movies_root)
    raw = pd.read_parquet(movies_root / "combined_movies_features.parquet")
    su = pd.read_parquet(movies_root / "combined_movies_surprise_uncertainty.parquet")
    assert len(raw) == len(su), "feature and metric tables are not row-aligned"
    stim = pd.concat([raw.drop(columns=["movie"]),
                      su.drop(columns=[c for c in ["time_s"] if c in su.columns])], axis=1)
    stim["movie"] = raw["movie"].str.replace("_", "", regex=False).to_numpy()
    stim["time_s"] = stim.groupby("movie").cumcount()
    stim = stim.rename(columns=lambda c: c if c in ("time_s", "movie") else f"mov_{c}")
    return stim.loc[:, ~stim.columns.duplicated()]


def add_covariates(frame, participants_tsv):
    """age and sex_male from the BIDS participants.tsv, joined on `sub`."""
    p = pd.read_csv(participants_tsv, sep="\t")
    p["sub"] = p["participant_id"].astype(str).str.removeprefix("sub-")
    p["sex_male"] = (p["sex"].astype(str).str.upper() == "M").astype(float)
    return frame.merge(p[["sub", "age", "sex_male"]], on="sub", how="left")


# =============================================================================== stimulus
@dataclass
class Films:
    names: list            # film name per film code
    time: list             # per film: sorted stimulus times (grid of ticks)
    cum: dict              # 'raw' | 'info' -> list per film of (n + 1, d) cumulative sums
    cols: dict             # 'raw' | 'info' -> column names
    other: np.ndarray      # film code -> film code used by the "stimulus of another film" control
    shift_frac: float      # circular shift (fraction of the film) of the time-shifted control

    def n(self, f):
        return len(self.time[f])

    def code(self, movies):
        lut = {m: i for i, m in enumerate(self.names)}
        return np.array([lut.get(m, -1) for m in movies], dtype=np.int64)


def _standardize(X):
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    Z = (X - mu) / sd
    return np.nan_to_num(Z, nan=0.0)


def build_films(stim, time_col="time_s", n_pca=10, info_cols=None, streams=STREAMS,
                scalar_raw=SCALAR_RAW, shift_frac=0.5, seed=0):
    """Stimulus table (one row per film x time) -> Films.

    raw  = PCA per embedding stream (n_pca components; streams with <= n_pca dims kept as is)
           + the scalar raw features, all standardized.
    info = the information metrics (surprise, uncertainty, interaction of every stream).
    PCA and scaling are fitted on the stimulus of all films: they use no brain data, and the
    films are known before scanning, so this leaks nothing about the test targets.
    """
    from sklearn.decomposition import PCA

    stim = stim.sort_values(["movie", time_col]).reset_index(drop=True)
    if info_cols is None:
        info_cols = [c for c in stim.columns if str(c).startswith(INFO_PREFIXES)]
    groups = {}
    for c in stim.columns:
        m = _EMB.match(str(c))
        if m and m.group(1) in streams:
            groups.setdefault(m.group(1), []).append(c)

    raw_parts, raw_cols = [], []
    for s in streams:
        if s not in groups:
            continue
        Z = _standardize(stim[groups[s]].to_numpy(np.float64))
        if Z.shape[1] > n_pca:
            Z = PCA(n_components=n_pca, random_state=seed).fit_transform(Z)
        raw_parts.append(Z)
        raw_cols += [f"{s}_{j}" for j in range(Z.shape[1])]
    sc = [c for c in scalar_raw if c in stim.columns]
    if sc:
        raw_parts.append(_standardize(stim[sc].to_numpy(np.float64)))
        raw_cols += [c[4:] for c in sc]
    raw = np.hstack(raw_parts) if raw_parts else np.zeros((len(stim), 0))
    info = (_standardize(stim[info_cols].to_numpy(np.float64)) if info_cols
            else np.zeros((len(stim), 0)))
    info_names = [c[4:] for c in info_cols]

    names = sorted(stim["movie"].unique())
    times, cum = [], {"raw": [], "info": []}
    for f in names:
        idx = np.flatnonzero(stim["movie"].to_numpy() == f)
        times.append(stim[time_col].to_numpy()[idx])
        for key, M in (("raw", raw), ("info", info)):
            X = M[idx]
            cum[key].append(np.vstack([np.zeros((1, X.shape[1])), np.cumsum(X, axis=0)]))
    other = (np.arange(len(names)) + 1) % len(names)   # each film -> the next one (a derangement)
    return Films(names, times, cum, {"raw": raw_cols, "info": info_names}, other, shift_frac)


def ticks_for(films, film_codes, times):
    """Exact position of each time on its film's stimulus grid; NaN where there is none."""
    out = np.full(len(times), np.nan)
    times = np.asarray(times, dtype=np.float64)
    for f in np.unique(film_codes):
        if f < 0:
            continue
        m = film_codes == f
        grid = np.asarray(films.time[f], dtype=np.float64)
        pos = np.searchsorted(grid, times[m])
        pos_c = np.clip(pos, 0, len(grid) - 1)
        ok = (pos < len(grid)) & np.isclose(grid[pos_c], times[m])
        out[np.flatnonzero(m)[ok]] = pos_c[ok]
    return out


def window_mean(films, which, film_codes, end_ticks, window, source="real"):
    """Mean of stimulus block `which` over ticks [end - window + 1, end] of each row's film.

    source: "real" | "shift" (same film, circularly shifted by shift_frac of its length)
            | "other" (the film films.other[f], same position modulo its length).
    Rows whose end tick falls outside the film (or is NaN) get NaN.
    """
    d = len(films.cols[which])
    end = np.asarray(end_ticks, dtype=np.float64)
    out = np.full((len(end), d), np.nan, dtype=np.float32)
    if d == 0:
        return out
    for f in np.unique(film_codes):
        if f < 0:
            continue
        idx = np.flatnonzero((film_codes == f) & np.isfinite(end))
        if not len(idx):
            continue
        e = end[idx].astype(np.int64)
        g, n = f, films.n(f)
        if source == "real":
            ok = (e >= 0) & (e < n)
        elif source == "shift":
            ok = e >= 0
            e = (e + int(round(films.shift_frac * n))) % n
        elif source == "other":
            g = films.other[f]
            ok = e >= 0
            e = e % films.n(g)
        else:
            raise ValueError(source)
        idx, e = idx[ok], e[ok]
        C = films.cum[which][g]
        s = np.maximum(e - window + 1, 0)
        out[idx] = ((C[e + 1] - C[s]) / (e - s + 1)[:, None]).astype(np.float32)
    return out


# ========================================================================= brain dynamics
def group_bounds(codes):
    codes = np.asarray(codes)
    starts = np.r_[0, np.flatnonzero(codes[1:] != codes[:-1]) + 1]
    return starts, np.r_[starts[1:], len(codes)]


def shift_rows(x, starts, ends, k):
    """x shifted by k rows within each group (k > 0: value k rows in the past; k < 0: future)."""
    x = np.asarray(x, dtype=np.float64)
    out = np.full(x.shape, np.nan)
    for s, e in zip(starts, ends):
        n = e - s
        if abs(k) >= n:
            continue
        if k >= 0:
            out[s + k:e] = x[s:e - k]
        else:
            out[s:e + k] = x[s - k:e]
    return out


def rolling_mean_std(X, starts, ends, w):
    """Trailing mean and SD over the last w rows (including the current one), within groups."""
    X = np.asarray(X, dtype=np.float64)
    X2 = X.ndim == 1
    if X2:
        X = X[:, None]
    mean = np.full(X.shape, np.nan)
    std = np.full(X.shape, np.nan)
    for s, e in zip(starts, ends):
        if e - s < w:
            continue
        x = X[s:e]
        c = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])
        c2 = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x * x, axis=0)])
        m = (c[w:] - c[:-w]) / w
        mean[s + w - 1:e] = m
        if w > 1:
            v = ((c2[w:] - c2[:-w]) - w * m * m) / (w - 1)
            std[s + w - 1:e] = np.sqrt(np.clip(v, 0, None))
    if X2:
        return mean[:, 0], std[:, 0]
    return mean, std


def modal_state(state, starts, ends, n_states, w):
    """Dominant state over the trailing w rows (ties: lowest code); NaN until w rows exist."""
    state = np.asarray(state, dtype=np.int64)
    if w == 1:
        return state.astype(np.float64)
    onehot = np.zeros((len(state), n_states))
    onehot[np.arange(len(state)), state] = 1.0
    m, _ = rolling_mean_std(onehot, starts, ends, w)
    out = np.argmax(np.nan_to_num(m, nan=-1.0), axis=1).astype(np.float64)
    out[np.isnan(m[:, 0])] = np.nan
    return out


def brain_features(state, latents, latent_cols, starts, ends, n_states,
                   state_lags, occ_windows, roll_windows):
    """Causal brain-dynamics features, one row per row of the series.

    hist : brain state s(t - k) for k in state_lags (k = 0 is the current state)
    lat  : current latents + their rolling mean and SD over each roll window
    dyn  : occupancy of each state and switch rate over each occupancy window, dwell time in
           the current state, and transition probabilities p(j | s(t)) estimated from the
           subject's own transitions up to t
    Returns {family: (array, column names)}.
    """
    state = np.asarray(state, dtype=np.int64)
    n = len(state)
    K = n_states
    out = {}

    cols, mats = [], []
    for k in state_lags:
        mats.append(shift_rows(state, starts, ends, k))
        cols.append(f"state_lag{k}")
    out["hist"] = (np.column_stack(mats), cols)

    cols, mats = [], []
    L = np.asarray(latents, dtype=np.float64)
    if L.size:
        mats.append(L)
        cols += list(latent_cols)
        for w in roll_windows:
            m, s = rolling_mean_std(L, starts, ends, w)
            mats += [m, s]
            cols += [f"{c}_mean{w}" for c in latent_cols] + [f"{c}_sd{w}" for c in latent_cols]
    out["lat"] = (np.column_stack(mats) if mats else np.zeros((n, 0)), cols)

    onehot = np.zeros((n, K))
    onehot[np.arange(n), state] = 1.0
    prev = shift_rows(state, starts, ends, 1)
    switch = np.where(np.isnan(prev), np.nan, (prev != state).astype(float))
    cols, mats = [], []
    for w in occ_windows:
        m, _ = rolling_mean_std(onehot, starts, ends, w)
        mats.append(m)
        cols += [f"occ{w}_s{k}" for k in range(K)]
        sw, _ = rolling_mean_std(np.nan_to_num(switch), starts, ends, w)
        sw[np.isnan(shift_rows(state, starts, ends, w))] = np.nan   # needs w + 1 rows
        mats.append(sw[:, None])
        cols.append(f"switch_rate{w}")
    dwell = np.full(n, np.nan)
    trans = np.full((n, K), np.nan)
    n_from = np.full(n, np.nan)
    for s, e in zip(starts, ends):
        st = state[s:e]
        change = np.r_[True, st[1:] != st[:-1]]
        run_start = np.maximum.accumulate(np.where(change, np.arange(e - s), 0))
        dwell[s:e] = np.arange(e - s) - run_start + 1
        if e - s < 2:
            continue
        tidx = st[:-1] * K + st[1:]
        T = np.zeros((e - s - 1, K * K))
        T[np.arange(e - s - 1), tidx] = 1.0
        C = np.cumsum(T, axis=0).reshape(e - s - 1, K, K)
        rows = C[np.arange(e - s - 1), st[1:]]          # counts out of the current state
        tot = rows.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            trans[s + 1:e] = np.where(tot[:, None] > 0, rows / tot[:, None], np.nan)
        n_from[s + 1:e] = tot
    mats += [dwell[:, None], trans, n_from[:, None]]
    cols += ["dwell"] + [f"p_next_s{k}" for k in range(K)] + ["n_departures"]
    out["dyn"] = (np.column_stack(mats), cols)
    return out


# ================================================================================= design
@dataclass
class Design:
    meta: pd.DataFrame        # one row per anchor: uid, uid_code, movie, film, pos, tick, state
    blocks: dict              # block name -> (float32 array [n_anchor, d], column names)
    horizons: list            # in rows
    Y: np.ndarray             # [n_anchor, n_h] target state (NaN where there is none)
    target_tick: np.ndarray   # [n_anchor, n_h] film tick of the target row
    films: Films
    stim_times: tuple         # subset of ("t", "h")
    stim_window_h: int
    target_stim_lag: int
    n_states: int
    state_values: np.ndarray  # original label of each state code
    base_valid: np.ndarray    # complete history + stimulus at t
    target_window: int = 1    # rows the target state is taken over (1 = a single row)

    def valid(self, h_idx):
        """Anchors usable at horizon h: complete history, stimulus, and a target."""
        v = self.base_valid & np.isfinite(self.Y[:, h_idx])
        if "h" in self.stim_times:
            end = self.target_tick[:, h_idx] - self.target_stim_lag
            with np.errstate(invalid="ignore"):
                v &= np.isfinite(end) & (end >= 0) & (end < self.meta["film_n"].to_numpy())
        return v

    def target_stim(self, rows, h_idx, which, source):
        end = self.target_tick[rows, h_idx] - self.target_stim_lag
        return window_mean(self.films, which, self.meta["film"].to_numpy()[rows], end,
                           self.stim_window_h, source)

    def stim_block_names(self, source):
        names = []
        for which in ("raw", "info"):
            if "t" in self.stim_times:
                names.append(f"stim_{which}_t:{source}")
            if "h" in self.stim_times:
                names.append(f"stim_{which}_h:{source}")
        return names


def build_design(frame, films, horizons, state_col, latent_cols, cov_cols, state_lags,
                 occ_windows, roll_windows, stim_windows_t, stim_window_h,
                 target_stim_lag=0, stim_times=("t", "h"), anchor_stride=1,
                 time_col="stim_time", target_window=1):
    """frame: one row per (subject, time) with columns uid, movie, `time_col`, `state_col`,
    latents and covariates. Rows of a subject must be consecutive samples of one grid.

    target_window = 1: the target is the state at t + h. target_window = W > 1: the target is
    the dominant state over [t + h, t + h + W - 1] (a smoothed state; W rows of future), and
    meta["state_mode"] is the dominant state over [t - W + 1, t] for the matching baseline."""
    frame = frame.sort_values(["uid", time_col]).reset_index(drop=True)
    uid = frame["uid"].to_numpy()
    starts, ends = group_bounds(uid)
    pos = np.concatenate([np.arange(e - s) for s, e in zip(starts, ends)])

    state_values = np.sort(frame[state_col].dropna().unique())
    assert frame[state_col].notna().all(), "the state column has missing values"
    state = np.searchsorted(state_values, frame[state_col].to_numpy())
    K = len(state_values)

    film = films.code(frame["movie"].to_numpy())
    assert (film >= 0).all(), f"films without stimulus: {sorted(set(frame['movie'][film < 0]))}"
    tick = ticks_for(films, film, frame[time_col].to_numpy())

    fam = brain_features(state, frame[list(latent_cols)].to_numpy(), latent_cols, starts, ends,
                         K, state_lags, occ_windows, roll_windows)
    mode = modal_state(state, starts, ends, K, target_window)
    Y = np.column_stack([shift_rows(mode, starts, ends, -(h + target_window - 1)) for h in horizons])
    T = np.column_stack([shift_rows(tick, starts, ends, -h) for h in horizons])

    anchor = (pos % anchor_stride) == 0
    a = np.flatnonzero(anchor)
    blocks = {k: (v[a].astype(np.float32), c) for k, (v, c) in fam.items()}
    blocks["cov"] = (frame[list(cov_cols)].to_numpy(np.float32)[a], list(cov_cols))
    blocks["filmtime"] = (np.column_stack([film[a], tick[a]]).astype(np.float32),
                          ["film_code", "elapsed_tick"])
    for source in ("real", "shift", "other"):
        for which in ("raw", "info"):
            mats, cols = [], []
            for w in stim_windows_t:
                mats.append(window_mean(films, which, film[a], tick[a], w, source))
                cols += [f"{which}_t{w}_{c}" for c in films.cols[which]]
            blocks[f"stim_{which}_t:{source}"] = (np.hstack(mats), cols)

    meta = pd.DataFrame({"uid": uid[a], "movie": frame["movie"].to_numpy()[a], "film": film[a],
                         "pos": pos[a], "tick": tick[a], "state": state[a], "state_mode": mode[a]})
    meta["uid_code"] = pd.factorize(meta["uid"], sort=True)[0]
    meta["film_n"] = [films.n(f) for f in meta["film"]]

    base_valid = np.isfinite(tick[a]) & np.isfinite(mode[a])
    for k in ("hist", "lat", "dyn", "cov"):
        if blocks[k][0].shape[1]:
            base_valid &= np.isfinite(blocks[k][0]).all(axis=1)
    if "t" in stim_times:
        for which in ("raw", "info"):
            base_valid &= np.isfinite(blocks[f"stim_{which}_t:real"][0]).all(axis=1)

    return Design(meta, blocks, list(horizons), Y[a], T[a], films, tuple(stim_times),
                  stim_window_h, target_stim_lag, K, state_values, base_valid, target_window)


# ============================================================================== variants
def default_variants(design, counterfactuals=True, lofo=True, brain_families=BRAIN_FAMILIES,
                     split_stim_times=False):
    """name -> list of blocks (or PERSISTENCE / PERSISTENCE_MODE). Families for
    leave-one-family-out: latents, state history, occupancy/transitions, raw stimulus,
    information metrics, covariates.

    split_stim_times: also fit the full model with the stimulus at t only (forecast from what
    has been seen) and at t + h only (encoding of the stimulus at the target time)."""
    brain = list(brain_families)
    stim = design.stim_block_names("real")
    v = {"Copy of current brain state": PERSISTENCE}
    if getattr(design, "target_window", 1) > 1:
        v["Copy of dominant recent state"] = PERSISTENCE_MODE
    v.update({
        "Autoregressive (state history)": ["hist", "cov"],
        "Brain dynamics only": brain + ["cov"],
        "Stimulus only": stim + ["cov"],
        "Brain dynamics + stimulus": brain + stim + ["cov"],
    })
    if split_stim_times and set(design.stim_times) == {"t", "h"}:
        v["Brain dynamics + stimulus at t only"] = brain + [b for b in stim if "_t:" in b] + ["cov"]
        v["Brain dynamics + stimulus at t+h only"] = brain + [b for b in stim if "_h:" in b] + ["cov"]
    if counterfactuals:
        v["Brain dynamics + film and elapsed time"] = brain + ["filmtime", "cov"]
        v["Brain dynamics + time-shifted stimulus"] = brain + design.stim_block_names("shift") + ["cov"]
        v["Brain dynamics + stimulus of another film"] = brain + design.stim_block_names("other") + ["cov"]
    if lofo:
        full = brain + stim + ["cov"]
        fams = {"latents": ["lat"] if "lat" in brain else [], "state history": ["hist"], "occupancy and transitions": ["dyn"],
                "raw stimulus features": [b for b in stim if b.startswith("stim_raw")],
                "information metrics": [b for b in stim if b.startswith("stim_info")],
                "covariates": ["cov"]}
        for name, drop in fams.items():
            if not drop:
                continue
            v[f"Full without {name}"] = [b for b in full if b not in drop]
    return v


def assemble(design, blocks, rows, h_idx):
    mats, cols = [], []
    for b in blocks:
        if b.startswith("stim_") and "_h:" in b:
            which, source = b[5:].split("_h:")
            mats.append(design.target_stim(rows, h_idx, which, source))
            cols += [f"{which}_h_{c}" for c in design.films.cols[which]]
        else:
            M, c = design.blocks[b]
            mats.append(M[rows])
            cols += list(c)
    X = np.hstack(mats).astype(np.float32) if mats else np.zeros((len(rows), 0), np.float32)
    return X, cols


# ================================================================================ splits
def forward_split(uid_code, pos, frac, h, embargo):
    """Per subject: `late` = rows after the first `frac` of the subject's rows; `early` = rows
    before it whose target (pos + h) lies more than `embargo` rows before the first late row."""
    d = pd.DataFrame({"u": uid_code, "p": pos})
    rank = d.groupby("u")["p"].rank(method="first", pct=True).to_numpy()
    late = rank > frac
    first_late = d["p"].where(late).groupby(d["u"]).transform("min").fillna(np.inf).to_numpy()
    early = (~late) & (pos + h + embargo < first_late)
    return early, late


def subject_folds(meta, n_folds, seed):
    """Fold of every subject, balanced within each film. -> array over anchors."""
    rng = np.random.default_rng(seed)
    subj = meta.drop_duplicates("uid_code")[["uid_code", "movie"]]
    fold_of_subject = {}
    offset = 0
    for _, g in subj.groupby("movie"):
        u = g["uid_code"].to_numpy().copy()
        rng.shuffle(u)
        for i, x in enumerate(u):
            fold_of_subject[x] = (i + offset) % n_folds
        offset += len(u)
    return meta["uid_code"].map(fold_of_subject).to_numpy()


def scheme_runs(scheme, time_fracs, n_folds, n_subject_reps, n_films=None):
    """[(rep, frac, seed, fold)] for one validation scheme.

    time          : forward split inside every viewer's session (same viewers, later moments)
    subjects      : held-out viewers, whole sessions (same films, same moments, new people)
    subjects_time : held-out viewers AND later moments
    films         : leave one film out (new film, new people). The only scheme in which a
                    stimulus feature cannot act as a time stamp of a moment seen in training.
    """
    if scheme == "films":
        return [(0, None, 0, k) for k in range(n_films)]
    if scheme == "time":
        return [(r, f, None, None) for r, f in enumerate(time_fracs)]
    if scheme == "subjects":
        return [(r, None, r, k) for r in range(n_subject_reps) for k in range(n_folds)]
    if scheme == "subjects_time":
        return [(r, f, r, k) for r, f in enumerate(time_fracs) for k in range(n_folds)]
    raise ValueError(scheme)


def split_masks(design, scheme, frac, seed, fold, n_folds, h, embargo, val_frac):
    """-> (fit, val, test) boolean arrays over anchors, before the validity mask."""
    m = design.meta
    u, p = m["uid_code"].to_numpy(), m["pos"].to_numpy()
    if scheme == "time":
        tr, te = forward_split(u, p, frac, h, embargo)
    elif scheme == "films":
        te = m["film"].to_numpy() == fold
        tr = ~te
    else:
        f = subject_folds(m, n_folds, seed)
        te, tr = f == fold, f != fold
        if scheme == "subjects_time":
            t_tr, t_te = forward_split(u, p, frac, h, embargo)
            te, tr = te & t_te, tr & t_tr
    # inner validation for early stopping, built like the outer split
    if scheme == "films":
        rng = np.random.default_rng(20_000 + fold)
        val_film = rng.choice(np.unique(m["film"].to_numpy()[tr]))
        val = tr & (m["film"].to_numpy() == val_film)
        fit = tr & ~val
    elif scheme == "subjects":
        sub_tr = np.unique(u[tr])
        rng = np.random.default_rng(10_000 + (seed or 0) * 100 + (fold or 0))
        n_val = max(1, int(round(val_frac * len(sub_tr))))
        val_subj = rng.choice(sub_tr, size=n_val, replace=False)
        val = tr & np.isin(u, val_subj)
        fit = tr & ~val
    else:
        idx = np.flatnonzero(tr)
        e, l = forward_split(u[idx], p[idx], 1 - val_frac, h, embargo)
        fit = np.zeros_like(tr)
        val = np.zeros_like(tr)
        fit[idx[e]] = True
        val[idx[l]] = True
    return fit, val, te


# ============================================================================== fitting
def _fit_predict(Xfit, yfit, Xval, yval, Xte, params, es_rounds, categorical=None):
    """categorical: column indices LightGBM treats as categorical (e.g. the current state)."""
    from lightgbm import LGBMClassifier, early_stopping

    m = LGBMClassifier(**params)
    keep = np.isin(yval, np.unique(yfit))
    if len(np.unique(yfit)) < 2:
        return np.full(len(Xte), yfit[0] if len(yfit) else -1)
    cat = {"categorical_feature": list(categorical)} if categorical else {}
    if keep.sum() >= 5:
        m.fit(Xfit, yfit, eval_set=[(Xval[keep], yval[keep])],
              callbacks=[early_stopping(stopping_rounds=es_rounds, verbose=False)], **cat)
    else:
        m.fit(np.vstack([Xfit, Xval]), np.r_[yfit, yval], **cat)
    return m.predict(Xte)


def confusion_by_subject(subj, y_true, y_pred, K):
    """-> (subject codes, counts [S, K, K]) with rows = true state, columns = predicted."""
    codes, inv = np.unique(subj, return_inverse=True)
    C = np.zeros((len(codes), K, K), dtype=np.int32)
    np.add.at(C, (inv, y_true.astype(int), y_pred.astype(int)), 1)
    return codes, C


def run_task(design, variants, scheme, rep, frac, seed, fold, h_idx, *, n_folds, embargo,
             val_frac, h_common_idx, params, es_rounds=20, min_train=50, min_test=5,
             categorical_state=False):
    """Fit every variant for one (scheme, split, horizon). Returns counts, not models."""
    h = design.horizons[h_idx]
    valid = design.valid(h_idx)
    fit, val, te = split_masks(design, scheme, frac, seed, fold, n_folds, h, embargo, val_frac)
    fit, val, te = fit & valid, val & valid, te & valid
    m = design.meta
    out = {"scheme": scheme, "rep": rep, "fold": fold, "h_idx": h_idx, "h": h,
           "n_train": int((fit | val).sum()), "n_test": int(te.sum()),
           "n_test_subjects": int(m.loc[te, "uid"].nunique()),
           "n_test_movies": int(m.loc[te, "movie"].nunique()), "counts": {}, "counts_common": {}}
    if out["n_train"] < min_train or out["n_test"] < min_test:
        return out
    y = design.Y[:, h_idx]
    common = None
    if h_common_idx is not None and h_idx <= h_common_idx:
        common = design.valid(h_common_idx)[te]
    i_fit, i_val, i_te = np.flatnonzero(fit), np.flatnonzero(val), np.flatnonzero(te)
    subj = m["uid_code"].to_numpy()[i_te]
    y_te = y[i_te].astype(int)
    for name, blocks in variants.items():
        if blocks == PERSISTENCE:
            pred = m["state"].to_numpy()[i_te]
        elif blocks == PERSISTENCE_MODE:
            pred = m["state_mode"].to_numpy()[i_te].astype(int)
        else:
            Xf, cols = assemble(design, blocks, i_fit, h_idx)
            Xv, _ = assemble(design, blocks, i_val, h_idx)
            Xt, _ = assemble(design, blocks, i_te, h_idx)
            cat = [j for j, c in enumerate(cols) if c.startswith("state_lag")] if categorical_state else None
            pred = _fit_predict(Xf, y[i_fit].astype(int), Xv, y[i_val].astype(int), Xt,
                                params, es_rounds, categorical=cat)
        out["counts"][name] = confusion_by_subject(subj, y_te, pred, design.n_states)
        if common is not None and common.any():
            out["counts_common"][name] = confusion_by_subject(subj[common], y_te[common],
                                                              pred[common], design.n_states)
    return out


def coverage_table(design, scheme, time_fracs, n_folds, n_subject_reps, embargo, val_frac):
    """Train / test sizes per horizon and split, without fitting anything."""
    rows = []
    for h_idx, h in enumerate(design.horizons):
        valid = design.valid(h_idx)
        pooled_te, n_train = {}, {}
        for rep, frac, seed, fold in scheme_runs(scheme, time_fracs, n_folds, n_subject_reps,
                                                 n_films=len(design.films.names)):
            fit, val, te = split_masks(design, scheme, frac, seed, fold, n_folds, h, embargo, val_frac)
            pooled_te[rep] = pooled_te.get(rep, np.zeros(len(te), bool)) | (te & valid)
            n_train.setdefault(rep, []).append(int(((fit | val) & valid).sum()))
        for rep, te in pooled_te.items():          # folds partition the subjects: pool them
            rows.append({"h": h, "rep": rep, "n_train": np.mean(n_train[rep]),
                         "n_test": int(te.sum()),
                         "n_test_movies": design.meta.loc[te, "movie"].nunique()})
    d = pd.DataFrame(rows)
    return d.groupby("h").agg(n_train_min=("n_train", "min"), n_test_min=("n_test", "min"),
                              n_test_max=("n_test", "max"),
                              test_movies_min=("n_test_movies", "min")).reset_index()


# =========================================================================== evaluation
def macro_f1(C):
    """Macro-F1 from a confusion matrix, over the states present in the truth or the forecasts
    (sklearn's default)."""
    C = np.asarray(C, dtype=np.float64)
    tp = np.diag(C)
    row, col = C.sum(axis=1), C.sum(axis=0)
    present = (row + col) > 0
    if not present.any():
        return np.nan
    f1 = 2 * tp[present] / (row[present] + col[present])
    return float(f1.mean())


def chance_matrix(Cs):
    """Expected confusion if forecasts were independent of the truth within each subject,
    keeping each subject's frequencies of true and forecast states."""
    Cs = np.asarray(Cs, dtype=np.float64)
    n = Cs.sum(axis=(1, 2))
    r, c = Cs.sum(axis=2), Cs.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        E = np.einsum("si,sj->sij", r, c) / n[:, None, None]
    return np.nan_to_num(E).sum(axis=0)


def collect(results, which="counts"):
    """Pool folds: {(scheme, rep, h, variant): (subject codes, counts [S, K, K])}."""
    pooled = {}
    for r in results:
        for v, (codes, C) in r[which].items():
            key = (r["scheme"], r["rep"], r["h"], v)
            if key in pooled:
                c0, C0 = pooled[key]
                pooled[key] = (np.r_[c0, codes], np.concatenate([C0, C]))
            else:
                pooled[key] = (codes, C)
    return pooled


def metrics_table(pooled):
    rows = []
    for (scheme, rep, h, v), (codes, C) in pooled.items():
        rows.append({"scheme": scheme, "rep": rep, "h": h, "variant": v,
                     "f1": macro_f1(C.sum(axis=0)), "chance": macro_f1(chance_matrix(C)),
                     "n_test": int(C.sum()), "n_subjects": len(codes)})
    d = pd.DataFrame(rows)
    d["f1_above_chance"] = d["f1"] - d["chance"]
    return d


def summarize(metrics):
    return (metrics.groupby(["scheme", "h", "variant"])
            .agg(f1=("f1", "mean"), f1_sd=("f1", "std"), chance=("chance", "mean"),
                 above_chance=("f1_above_chance", "mean"), n_test=("n_test", "mean"))
            .reset_index())


def bootstrap_delta(pooled, scheme, a, b, n_boot=1000, seed=0):
    """F1(a) - F1(b) per horizon, subjects resampled with replacement (same draw for a and b,
    averaged over repeats). -> h, delta, lo, hi (95 %), p_one_sided (share of draws <= 0)."""
    rng = np.random.default_rng(seed)
    keys = sorted({(h, rep) for (s, rep, h, v) in pooled if s == scheme and v == a})
    by_h = {}
    for h, rep in keys:
        if (scheme, rep, h, b) not in pooled:
            continue
        ca, Ca = pooled[(scheme, rep, h, a)]
        cb, Cb = pooled[(scheme, rep, h, b)]
        common = np.intersect1d(ca, cb)            # same test subjects for both variants
        ia = pd.Index(ca).get_indexer(common)
        ib = pd.Index(cb).get_indexer(common)
        by_h.setdefault(h, []).append((Ca[ia], Cb[ib]))
    rows = []
    for h, pairs in sorted(by_h.items()):
        obs = np.mean([macro_f1(A.sum(0)) - macro_f1(B.sum(0)) for A, B in pairs])
        draws = np.empty(n_boot)
        for i in range(n_boot):
            d = []
            for A, B in pairs:
                w = rng.multinomial(len(A), np.full(len(A), 1 / len(A)))
                d.append(macro_f1(np.tensordot(w, A, 1)) - macro_f1(np.tensordot(w, B, 1)))
            draws[i] = np.mean(d)
        rows.append({"h": h, "delta": obs, "lo": np.nanpercentile(draws, 2.5),
                     "hi": np.nanpercentile(draws, 97.5), "p_one_sided": float(np.mean(draws <= 0))})
    return pd.DataFrame(rows)


def per_film_table(pooled, design):
    """Macro-F1 per film (subjects grouped by the film they watched), mean over repeats."""
    film_of = design.meta.drop_duplicates("uid_code").set_index("uid_code")["movie"]
    rows = []
    for (scheme, rep, h, v), (codes, C) in pooled.items():
        films = film_of.loc[codes].to_numpy()
        for f in np.unique(films):
            rows.append({"scheme": scheme, "rep": rep, "h": h, "variant": v, "movie": f,
                         "f1": macro_f1(C[films == f].sum(0)), "n_test": int(C[films == f].sum())})
    d = pd.DataFrame(rows)
    return d.groupby(["scheme", "h", "variant", "movie"]).agg(f1=("f1", "mean"),
                                                              n_test=("n_test", "mean")).reset_index()


# ================================================================================ plots
def plot_f1(ax, summary, scheme, variants, colors, h_to_min, shade_from=None, chance_of=None,
            title=None):
    s = summary[summary["scheme"] == scheme]
    for v in variants:
        d = s[s["variant"] == v].sort_values("h")
        if d.empty:
            continue
        x = np.array([h_to_min(h) for h in d["h"]])
        ax.plot(x, d["f1"], color=colors.get(v), label=v, lw=1.8)
        sd = d["f1_sd"].fillna(0).to_numpy()
        ax.fill_between(x, d["f1"] - sd, d["f1"] + sd, color=colors.get(v), alpha=0.15, lw=0)
    if chance_of is not None:
        d = s[s["variant"] == chance_of].sort_values("h")
        ax.plot([h_to_min(h) for h in d["h"]], d["chance"], color="0.4", ls=":", lw=1.2,
                label=f"chance ({chance_of})")
    if shade_from is not None:
        ax.axvspan(h_to_min(shade_from) - 0.5, ax.get_xlim()[1], color="0.92", zorder=0)
    ax.set_xlabel("Forecast horizon (minutes)")
    ax.set_ylabel("F1 (macro)")
    ax.set_ylim(0, 1)
    ax.grid(True, ls="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    if title:
        ax.set_title(title, fontsize=10)


def plot_delta(ax, delta, h_to_min, color, label):
    d = delta.sort_values("h")
    x = np.array([h_to_min(h) for h in d["h"]])
    ax.axhline(0, color="0.3", lw=0.8)
    ax.plot(x, d["delta"], color=color, marker="o", ms=3, lw=1.5, label=label)
    ax.fill_between(x, d["lo"], d["hi"], color=color, alpha=0.18, lw=0)
    ax.set_xlabel("Forecast horizon (minutes)")
    ax.set_ylabel("Δ macro-F1 (95 % CI)")
    ax.grid(True, ls="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)


# ================================================================ occupancy target (v7)
CLIMATOLOGY = "climatology"          # forecast = mean occupancy of the training anchors
COPY_OCC = "copy_occupancy"          # forecast = occupancy over the last target_window rows
COPY_OCC_LONG = "copy_occupancy_long"  # forecast = occupancy over the last long_window rows


def add_occupancy_target(design, frame, state_col, long_window=600, time_col="stim_time"):
    """Adds to `design` (built by build_design with target_window = W):
    Yocc [n_anchor, n_h, K]  share of each state over [t + h, t + h + W - 1]
    occ_now [n_anchor, K]    share over [t - W + 1, t]       (copy baseline)
    occ_long [n_anchor, K]   share over the last long_window rows (the viewer's recent trait)
    Must use the same frame, sorted the same way, and the same anchor stride as build_design."""
    W = design.target_window
    frame = frame.sort_values(["uid", time_col]).reset_index(drop=True)
    starts, ends = group_bounds(frame["uid"].to_numpy())
    pos = np.concatenate([np.arange(e - s) for s, e in zip(starts, ends)])
    state = np.searchsorted(design.state_values, frame[state_col].to_numpy())
    K = design.n_states
    onehot = np.zeros((len(state), K))
    onehot[np.arange(len(state)), state] = 1.0
    occ, _ = rolling_mean_std(onehot, starts, ends, W)
    occ_l, _ = rolling_mean_std(onehot, starts, ends, long_window)
    stride = int(np.diff(design.meta["pos"].to_numpy()[:2])[0]) if len(design.meta) > 1 else 1
    a = np.flatnonzero((pos % stride) == 0)
    assert len(a) == len(design.meta), "frame does not match the design"
    Yocc = np.stack([np.column_stack([shift_rows(occ[:, k], starts, ends, -(h + W - 1))[a]
                                      for k in range(K)]) for h in design.horizons], axis=1)
    design.Yocc = Yocc.astype(np.float32)
    design.occ_now = occ[a].astype(np.float32)
    design.occ_long = occ_l[a].astype(np.float32)
    return design


def occupancy_variants(design, counterfactuals=True, brain_families=BRAIN_FAMILIES):
    brain = list(brain_families)
    stim = design.stim_block_names("real")
    v = {"Climatology": CLIMATOLOGY,
         "Copy of recent occupancy": COPY_OCC,
         "Copy of long-run occupancy": COPY_OCC_LONG,
         "Brain dynamics only": brain + ["cov"],
         "Stimulus only": stim + ["cov"],
         "Brain dynamics + stimulus": brain + stim + ["cov"]}
    if set(design.stim_times) == {"t", "h"}:
        v["Brain dynamics + stimulus at t only"] = brain + [b for b in stim if "_t:" in b] + ["cov"]
        v["Brain dynamics + stimulus at t+h only"] = brain + [b for b in stim if "_h:" in b] + ["cov"]
    if counterfactuals:
        v["Brain dynamics + film and elapsed time"] = brain + ["filmtime", "cov"]
        v["Brain dynamics + time-shifted stimulus"] = brain + design.stim_block_names("shift") + ["cov"]
        v["Brain dynamics + stimulus of another film"] = brain + design.stim_block_names("other") + ["cov"]
    return v


def _fit_predict_occ(Xfit, Yfit, Xval, Yval, Xte, params, es_rounds, categorical=None):
    """One LightGBM per state, cross-entropy objective on shares in [0, 1]; forecasts are
    renormalised to sum to 1."""
    import warnings
    from lightgbm import LGBMRegressor, early_stopping

    warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    cat = {"categorical_feature": list(categorical)} if categorical else {}
    P = np.zeros((len(Xte), Yfit.shape[1]))
    for k in range(Yfit.shape[1]):
        if Yfit[:, k].max() == Yfit[:, k].min():
            P[:, k] = Yfit[0, k]
            continue
        m = LGBMRegressor(objective="cross_entropy", **params)
        if len(Xval) >= 5:
            m.fit(Xfit, Yfit[:, k], eval_set=[(Xval, Yval[:, k])],
                  callbacks=[early_stopping(stopping_rounds=es_rounds, verbose=False)], **cat)
        else:
            m.fit(np.vstack([Xfit, Xval]), np.r_[Yfit[:, k], Yval[:, k]], **cat)
        P[:, k] = m.predict(Xte)
    P = np.clip(P, 1e-6, None)
    return P / P.sum(axis=1, keepdims=True)


def occ_errors_by_subject(subj, Y, P):
    """-> (subject codes, {'sse': [S, K] squared error per state, 'tv': [S] summed total
    variation distance, 'n': [S]})."""
    codes, inv = np.unique(subj, return_inverse=True)
    S, K = len(codes), Y.shape[1]
    sse = np.zeros((S, K))
    np.add.at(sse, inv, (P - Y) ** 2)
    tv = np.zeros(S)
    np.add.at(tv, inv, 0.5 * np.abs(P - Y).sum(axis=1))
    n = np.bincount(inv, minlength=S).astype(float)
    return codes, {"sse": sse, "tv": tv, "n": n}


def run_task_occ(design, variants, scheme, rep, frac, seed, fold, h_idx, *, n_folds, embargo,
                 val_frac, h_common_idx, params, es_rounds=20, min_train=50, min_test=5,
                 categorical_state=False):
    """Occupancy version of run_task. Every variant's errors are stored per test subject,
    together with those of the climatology (training mean), for the skill score."""
    h = design.horizons[h_idx]
    Yh = design.Yocc[:, h_idx]
    valid = design.valid(h_idx) & np.isfinite(Yh).all(axis=1) & np.isfinite(design.occ_long).all(axis=1)
    fit, val, te = split_masks(design, scheme, frac, seed, fold, n_folds, h, embargo, val_frac)
    fit, val, te = fit & valid, val & valid, te & valid
    m = design.meta
    out = {"scheme": scheme, "rep": rep, "fold": fold, "h_idx": h_idx, "h": h,
           "n_train": int((fit | val).sum()), "n_test": int(te.sum()),
           "n_test_subjects": int(m.loc[te, "uid"].nunique()),
           "n_test_movies": int(m.loc[te, "movie"].nunique()), "err": {}, "err_common": {}}
    if out["n_train"] < min_train or out["n_test"] < min_test:
        return out
    common = None
    if h_common_idx is not None and h_idx <= h_common_idx:
        Yc = design.Yocc[:, h_common_idx]
        common = (design.valid(h_common_idx) & np.isfinite(Yc).all(axis=1))[te]
    i_fit, i_val, i_te = np.flatnonzero(fit), np.flatnonzero(val), np.flatnonzero(te)
    subj = m["uid_code"].to_numpy()[i_te]
    Y_te = Yh[i_te]
    clim = Yh[np.r_[i_fit, i_val]].mean(axis=0)
    for name, blocks in variants.items():
        if blocks == CLIMATOLOGY:
            P = np.tile(clim, (len(i_te), 1))
        elif blocks == COPY_OCC:
            P = design.occ_now[i_te].astype(float)
        elif blocks == COPY_OCC_LONG:
            P = design.occ_long[i_te].astype(float)
        else:
            Xf, cols = assemble(design, blocks, i_fit, h_idx)
            Xv, _ = assemble(design, blocks, i_val, h_idx)
            Xt, _ = assemble(design, blocks, i_te, h_idx)
            cat = [j for j, c in enumerate(cols) if c.startswith("state_lag")] if categorical_state else None
            P = _fit_predict_occ(Xf, Yh[i_fit], Xv, Yh[i_val], Xt, params, es_rounds, categorical=cat)
        out["err"][name] = occ_errors_by_subject(subj, Y_te, P)
        if common is not None and common.any():
            out["err_common"][name] = occ_errors_by_subject(subj[common], Y_te[common], P[common])
    return out


def collect_occ(results, which="err"):
    """Pool folds: {(scheme, rep, h, variant): (subject codes, {sse, tv, n})}."""
    pooled = {}
    for r in results:
        for v, (codes, e) in r[which].items():
            key = (r["scheme"], r["rep"], r["h"], v)
            if key in pooled:
                c0, e0 = pooled[key]
                pooled[key] = (np.r_[c0, codes], {k: np.concatenate([e0[k], e[k]]) for k in e})
            else:
                pooled[key] = (codes, e)
    return pooled


def _skill(e, e_ref):
    """Brier skill score vs the reference (1 = perfect, 0 = as good as the reference)."""
    return 1.0 - e["sse"].sum() / e_ref["sse"].sum()


def occ_metrics_table(pooled, reference="Climatology"):
    rows = []
    for (scheme, rep, h, v), (codes, e) in pooled.items():
        ref = pooled.get((scheme, rep, h, reference))
        n = e["n"].sum()
        row = {"scheme": scheme, "rep": rep, "h": h, "variant": v,
               "brier": e["sse"].sum() / n, "tv": e["tv"].sum() / n, "n_test": int(n),
               "n_subjects": len(codes)}
        if ref is not None:
            idx = pd.Index(ref[0]).get_indexer(codes)
            r = {k: x[idx] for k, x in ref[1].items()}
            row["skill"] = _skill(e, r)
            sse_k, ref_k = e["sse"].sum(0), r["sse"].sum(0)
            for k in range(len(sse_k)):
                row[f"skill_s{k}"] = 1 - sse_k[k] / ref_k[k] if ref_k[k] > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def occ_summarize(metrics):
    cols = [c for c in metrics.columns if c.startswith("skill_s") and c[7:].isdigit()]
    agg = dict(skill=("skill", "mean"), skill_sd=("skill", "std"), brier=("brier", "mean"),
               tv=("tv", "mean"), n_test=("n_test", "mean"))
    agg.update({c: (c, "mean") for c in cols})
    return metrics.groupby(["scheme", "h", "variant"]).agg(**agg).reset_index()


def occ_bootstrap_delta(pooled, scheme, a, b, reference="Climatology", n_boot=1000, seed=0):
    """skill(a) - skill(b) per horizon, test subjects resampled (same draw for a, b and the
    reference). -> h, delta, lo, hi (95 %), p_one_sided."""
    rng = np.random.default_rng(seed)
    by_h = {}
    for (s, rep, h, v) in pooled:
        if s != scheme or v != a or (s, rep, h, b) not in pooled or (s, rep, h, reference) not in pooled:
            continue
        ca, ea = pooled[(s, rep, h, a)]
        cb, eb = pooled[(s, rep, h, b)]
        cr, er = pooled[(s, rep, h, reference)]
        common = np.intersect1d(np.intersect1d(ca, cb), cr)
        get = lambda c, e: e["sse"][pd.Index(c).get_indexer(common)].sum(1)
        by_h.setdefault(h, []).append((get(ca, ea), get(cb, eb), get(cr, er)))
    rows = []
    for h, trip in sorted(by_h.items()):
        obs = np.mean([(B.sum() - A.sum()) / R.sum() for A, B, R in trip])
        draws = np.empty(n_boot)
        for i in range(n_boot):
            d = []
            for A, B, R in trip:
                w = rng.multinomial(len(A), np.full(len(A), 1 / len(A)))
                d.append((w @ B - w @ A) / (w @ R))
            draws[i] = np.mean(d)
        rows.append({"h": h, "delta": obs, "lo": np.percentile(draws, 2.5),
                     "hi": np.percentile(draws, 97.5), "p_one_sided": float(np.mean(draws <= 0))})
    return pd.DataFrame(rows)


def occ_per_film_table(pooled, design, reference="Climatology"):
    film_of = design.meta.drop_duplicates("uid_code").set_index("uid_code")["movie"]
    rows = []
    for (scheme, rep, h, v), (codes, e) in pooled.items():
        ref = pooled.get((scheme, rep, h, reference))
        if ref is None:
            continue
        r = ref[1]["sse"][pd.Index(ref[0]).get_indexer(codes)].sum(1)
        a = e["sse"].sum(1)
        films = film_of.loc[codes].to_numpy()
        for f in np.unique(films):
            sel = films == f
            rows.append({"scheme": scheme, "rep": rep, "h": h, "variant": v, "movie": f,
                         "skill": 1 - a[sel].sum() / r[sel].sum(), "n_test": int(e["n"][sel].sum())})
    d = pd.DataFrame(rows)
    return d.groupby(["scheme", "h", "variant", "movie"]).agg(skill=("skill", "mean"),
                                                              n_test=("n_test", "mean")).reset_index()
