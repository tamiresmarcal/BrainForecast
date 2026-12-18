#!/usr/bin/env python3
"""Diagnose the brain-state series used as forecasting targets (no model fitting).

For the earlier dFC states (v3/v4, per interval) and the Project 1 states (v5/v6, per TR):

1. time grid: steps between rows, rows per session
2. occupancy: overall, and how concentrated each viewer is (the "trait" part of a state)
3. dwell times: run lengths of the same state
4. persistence curve: agreement P(s(t+k) = s(t)) and macro-F1 of "copy s(t)" at every lag k,
   with the within-viewer chance level used by the forecasts (same occupancy, no timing)
5. smoothed states (per TR only): the same curve for the dominant state over W seconds
6. latent autocorrelation (per TR only)
7. stimulus locking: share of viewers of a film in the same state at the same second,
   vs the same with each viewer's series circularly shifted

Writes figures/states_diagnostic/{states_diagnostic.md, persistence.png, persistence.pdf}.
Light (minutes, one process): runs on a login node inside the container, e.g.

    apptainer exec --bind ... <image>.sif python3 scripts/diagnose_states.py

Paths: the same environment variables as the forecasts (BRAINFORECAST_INPUTS,
BRAINFORECAST_PARTICIPANTS, FMRIDECOMP_OUTPUT_ROOT, FMRIDECOMP_MODELLING_VERSION,
FMRIDECOMP_PARTICIPANTS); BRAINFORECAST_DIAG_OUT overrides the output folder.
"""
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
import forecast_lgbm as fl  # noqa: E402

INPUTS = os.environ.get("BRAINFORECAST_INPUTS", "/home/tamires/projects/rpp-aevans-ab/tamires/BrainForecast/inputs")
PARTICIPANTS_TSV = os.environ.get("BRAINFORECAST_PARTICIPANTS",
                                  "/home/tamires/projects/rpp-aevans-ab/tamires/cohorts/ds002837/participants.tsv")
P1_ROOT = os.environ.get("FMRIDECOMP_OUTPUT_ROOT", "/project/6008063/tamires/DecomposingfMRI/outputs")
P1_VERSION = os.environ.get("FMRIDECOMP_MODELLING_VERSION", "v0")
P1_PARTICIPANTS = os.environ.get("FMRIDECOMP_PARTICIPANTS",
                                 "/project/6008063/tamires/DecomposingfMRI/config/ds002837_participants.csv")
OUT = Path(os.environ.get("BRAINFORECAST_DIAG_OUT", REPO / "figures" / "states_diagnostic"))

V4_STATES = "ThresholdCluster_pca3_8"
P1_STATES = "ThresholdCluster_umap3_8"
V4_LAGS = list(range(1, 19))
P1_LAGS = list(range(1, 61)) + list(range(65, 301, 5)) + [450, 600, 900, 1350, 1800, 2700]
SMOOTH_WINDOWS = [10, 30, 60]


# ------------------------------------------------------------------------------ helpers
def md(df, fmt="{:.3f}"):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda x: "" if pd.isna(x) else fmt.format(x))
    df = df.reset_index()
    rows = ["| " + " | ".join(map(str, r)) + " |" for r in df.astype(str).to_numpy()]
    return "\n".join(["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns), *rows])


def codes_of(frame, col):
    values = np.sort(frame[col].dropna().unique())
    return np.searchsorted(values, frame[col].to_numpy()), len(values)


def persistence_curve(state, uid_code, starts, ends, K, lags, future=None):
    """agreement, copy macro-F1 and within-viewer chance macro-F1 at each lag.
    future: series compared at t + k (default: state itself)."""
    future = state if future is None else future
    n_sub = uid_code.max() + 1
    rows = []
    for k in lags:
        fut = fl.shift_rows(future, starts, ends, -k)
        ok = np.isfinite(fut) & np.isfinite(state)
        if ok.sum() == 0:
            rows.append({"lag": k, "agreement": np.nan, "copy_f1": np.nan, "chance_f1": np.nan, "n": 0})
            continue
        a, b, u = state[ok].astype(int), fut[ok].astype(int), uid_code[ok]
        C = np.zeros((n_sub, K, K))
        np.add.at(C, (u, b, a), 1)                       # rows = truth s(t+k), cols = forecast s(t)
        C = C[C.sum(axis=(1, 2)) > 0]
        rows.append({"lag": k, "agreement": float((a == b).mean()),
                     "copy_f1": fl.macro_f1(C.sum(axis=0)),
                     "chance_f1": fl.macro_f1(fl.chance_matrix(C)), "n": int(ok.sum())})
    return pd.DataFrame(rows)


def dwell_table(state, starts, ends, step_s):
    runs = []
    for s, e in zip(starts, ends):
        st = state[s:e]
        change = np.flatnonzero(np.r_[True, st[1:] != st[:-1], True])
        lengths = np.diff(change)
        runs.append(pd.DataFrame({"state": st[change[:-1]], "len": lengths}))
    r = pd.concat(runs, ignore_index=True)
    q = r["len"].quantile([0.1, 0.5, 0.9])
    overall = pd.DataFrame({"runs": [len(r)], "mean (rows)": [r["len"].mean()],
                            "p10": [q[0.1]], "median": [q[0.5]], "p90": [q[0.9]],
                            "share of 1-row runs": [(r["len"] == 1).mean()],
                            "mean (s)": [r["len"].mean() * step_s]}, index=["all states"])
    per_state = r.groupby("state")["len"].agg(["count", "mean", "median", "max"])
    per_state.index = [f"s{i}" for i in per_state.index]
    return overall, per_state


def occupancy_table(state, uid, K):
    d = pd.DataFrame({"uid": uid, "s": state})
    overall = d["s"].value_counts(normalize=True).reindex(range(K), fill_value=0)
    per = d.groupby("uid")["s"].value_counts(normalize=True).unstack(fill_value=0)
    top = per.max(axis=1)
    srt = np.sort(per.to_numpy(), axis=1)[:, ::-1].cumsum(axis=1)
    n80 = (srt < 0.8).sum(axis=1) + 1
    summary = pd.DataFrame({
        "share of most-occupied state per viewer (mean)": [top.mean()],
        "(min / max)": [f"{top.min():.2f} / {top.max():.2f}"],
        "states covering 80 % of a viewer's time (mean)": [n80.mean()],
        "states never visited per viewer (mean)": [(per.to_numpy() == 0).sum(axis=1).mean()],
    }, index=["viewers"])
    return pd.DataFrame({"overall share": overall.to_numpy()}, index=[f"s{i}" for i in range(K)]), summary


def grid_table(frame, time_col):
    d = frame.sort_values(["uid", time_col])
    steps = d.groupby("uid")[time_col].diff().dropna()
    n = d.groupby("uid").size()
    dup = d.duplicated(["uid", time_col]).sum()
    vc = steps.value_counts().head(5)
    return pd.DataFrame({"steps (value: count)": ["; ".join(f"{k:g}: {v}" for k, v in vc.items())],
                         "rows per session (min / median / max)": [f"{n.min()} / {int(n.median())} / {n.max()}"],
                         "duplicated (uid, time)": [int(dup)], "sessions": [len(n)]}, index=["grid"])


def latent_autocorr(frame, latent_cols, starts, ends, lags):
    X = frame[latent_cols].to_numpy(float)
    out = {}
    for j, c in enumerate(latent_cols):
        x = X[:, j].copy()
        for s, e in zip(starts, ends):
            x[s:e] -= np.nanmean(x[s:e])
        row = {}
        for k in lags:
            y = fl.shift_rows(x, starts, ends, -k)
            ok = np.isfinite(x) & np.isfinite(y)
            row[k] = np.corrcoef(x[ok], y[ok])[0, 1] if ok.sum() > 2 else np.nan
        out[c] = row
    t = pd.DataFrame(out).T
    t.columns = [f"{k} s" for k in t.columns]
    return t


def stimulus_locking(frame, state, K, rng):
    """Mean share of a film's viewers in the modal state at each second, real vs shifted."""
    d = frame[["uid", "movie", "stim_time"]].copy()
    d["s"] = state
    rows = []
    for movie, g in d.groupby("movie"):
        piv = g.pivot_table(index="stim_time", columns="uid", values="s", aggfunc="first")
        if piv.shape[1] < 2:
            continue
        M = piv.to_numpy()

        def modal_share(A):
            ok = np.isfinite(A)
            cnt = np.stack([(A == k).sum(axis=1) for k in range(K)], axis=1)
            n = ok.sum(axis=1)
            keep = n >= 2
            return float((cnt.max(axis=1)[keep] / n[keep]).mean())

        real = modal_share(M)
        shifted = []
        for _ in range(20):
            S = M.copy()
            for j in range(S.shape[1]):
                col = S[:, j]
                ok = np.flatnonzero(np.isfinite(col))
                if len(ok) > 1:
                    col[ok] = np.roll(col[ok], rng.integers(1, len(ok)))
            shifted.append(modal_share(S))
        rows.append({"movie": movie, "viewers": piv.shape[1], "seconds": piv.shape[0],
                     "same-state share (real)": real, "circularly shifted (mean of 20)": np.mean(shifted),
                     "excess": real - np.mean(shifted)})
    return pd.DataFrame(rows).set_index("movie")


# ------------------------------------------------------------------------------ data
def load_v4():
    p = Path(INPUTS) / "brain_observed_dynamic_per_interval.parquet"
    if not p.exists():
        return None
    b = pd.read_parquet(p)
    if V4_STATES not in b.columns:
        return None
    if "movie" not in b.columns and Path(PARTICIPANTS_TSV).exists():
        part = pd.read_csv(PARTICIPANTS_TSV, sep="\t")
        part["sub"] = range(1, len(part) + 1)            # same mapping as v2-v4
        b = b.merge(part[["sub", "task"]].rename(columns={"task": "movie"}), on="sub", how="left")
    b["uid"] = (b["cohort"].astype(str) if "cohort" in b.columns else "ds002837") + "/" + b["sub"].astype(str)
    b["movie"] = b.get("movie", pd.Series("?", index=b.index)).astype(str)
    b = b.rename(columns={"time_s": "stim_time"}).sort_values(["uid", "stim_time"]).reset_index(drop=True)
    return b


def load_p1():
    try:
        frame, latent_cols = fl.load_p1_states(P1_ROOT, P1_STATES, version=P1_VERSION,
                                               participants_csv=P1_PARTICIPANTS)
    except AssertionError as e:
        print("Project 1 states not loaded:", e)
        return None, []
    return frame, latent_cols


# ------------------------------------------------------------------------------ main
def section(name, frame, state_col, lags, step_s, latent_cols=(), per_tr=False):
    L = [f"## {name}", ""]
    state, K = codes_of(frame, state_col)
    uid = frame["uid"].to_numpy()
    starts, ends = fl.group_bounds(uid)
    uid_code = pd.factorize(uid)[0]
    L += ["### Time grid", "", md(grid_table(frame, "stim_time")), ""]
    occ, occ_sum = occupancy_table(state, uid, K)
    L += ["### Occupancy", "", md(occ.T), "", md(occ_sum), ""]
    dw, dw_state = dwell_table(state, starts, ends, step_s)
    L += [f"### Dwell times (one row = {step_s:g} s)", "", md(dw), "", md(dw_state.T, "{:.1f}"), ""]

    curve = persistence_curve(state.astype(float), uid_code, starts, ends, K, lags)
    curve["seconds"] = curve["lag"] * step_s
    show = curve if not per_tr else curve[curve["lag"].isin(
        [1, 2, 3, 5, 10, 15, 20, 30, 40, 45, 50, 55, 60, 90, 120, 150, 200, 300, 600, 900, 1800, 2700])]
    L += ["### Persistence: s(t + k) vs s(t)", "",
          "`agreement` = P(s(t+k) = s(t)); `copy_f1` = macro-F1 of forecasting s(t); "
          "`chance_f1` = within-viewer chance (same occupancy, no timing), as in the forecasts.", "",
          md(show.set_index("lag")[["seconds", "agreement", "copy_f1", "chance_f1", "n"]], "{:.3f}"), ""]
    if per_tr:
        a = curve.set_index("lag")["agreement"]
        v = a.loc[1:60]                                   # consecutive 1-s lags
        loc_max = [k for i, k in enumerate(v.index[1:-1], 1)
                   if v.iloc[i] > v.iloc[i - 1] and v.iloc[i] >= v.iloc[i + 1]]
        L += [f"Lowest agreement within the first minute: lag {int(v.idxmin())} s ({v.min():.3f}); "
              f"local maxima between 2 and 59 s (agreement rising again = periodic or noisy labels): "
              + (", ".join(f"{k} s ({a[k]:.3f})" for k in sorted(loc_max, key=lambda k: -a[k])[:6]) or "none"), ""]

    curves = {"s(t)": curve}
    if per_tr:
        rows = []
        for w in SMOOTH_WINDOWS:
            mode = fl.modal_state(state, starts, ends, K, w)
            c = persistence_curve(mode, uid_code, starts, ends, K, lags,
                                  future=fl.shift_rows(mode, starts, ends, -(w - 1)))
            c["W"] = w
            rows.append(c)
            curves[f"dominant over {w} s"] = c
        sm = pd.concat(rows)
        sel = [5, 15, 30, 60, 150, 300, 600, 900, 1800, 2700]
        t = sm[sm["lag"].isin(sel)].pivot_table(index="W", columns="lag", values=["copy_f1", "chance_f1"])
        L += ["### Smoothed target: dominant state over W s, future window [t+k, t+k+W-1] vs past [t-W+1, t]", "",
              "Columns = horizon k in seconds (the v6 target with `TARGET_WINDOW = W`).", "",
              md(t.swaplevel(axis=1).sort_index(axis=1)), ""]
        if latent_cols:
            L += ["### Latent autocorrelation (within session, demeaned)", "",
                  md(latent_autocorr(frame, list(latent_cols), starts, ends, [1, 2, 5, 10, 15, 30, 60, 150, 300])), ""]
        L += ["### Stimulus locking: viewers of a film in the same state at the same second", "",
              md(stimulus_locking(frame, state, K, np.random.default_rng(0))), ""]

    per_film = []
    for movie, g in frame.assign(_s=state).groupby("movie"):
        st, gu = g["_s"].to_numpy().astype(float), g["uid"].to_numpy()
        s0, e0 = fl.group_bounds(gu)
        sel = [1, 5, 15, 30, 60] if per_tr else [1, 3, 6, 12]
        c = persistence_curve(st, pd.factorize(gu)[0], s0, e0, K, sel)
        per_film.append(c.set_index("lag")["agreement"].rename(movie))
    pf = pd.DataFrame(per_film)
    pf.columns = [f"{k * step_s:g} s" for k in pf.columns]
    L += ["### Agreement P(s(t+k) = s(t)) per film", "", md(pf), ""]
    return "\n".join(L), curves, step_s


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    text = ["# Brain-state series diagnostic", "",
            "Earlier dFC states (v3/v4) and Project 1 states (v5/v6). No model is fitted.", ""]
    plots = []
    v4 = load_v4()
    if v4 is not None:
        step = float(v4.groupby("uid")["stim_time"].diff().mean())
        t, curves, _ = section(f"Earlier dFC states `{V4_STATES}` (per interval, mean step {step:.0f} s)",
                               v4, V4_STATES, V4_LAGS, step)
        text.append(t); plots.append(("dFC states (v4)", curves, step))
    else:
        text += ["## Earlier dFC states: not found", ""]
    p1, latent_cols = load_p1()
    if p1 is not None:
        t, curves, _ = section(f"Project 1 states `{P1_STATES}` (per TR, 1 s)", p1, P1_STATES, P1_LAGS, 1.0,
                               latent_cols=latent_cols, per_tr=True)
        text.append(t); plots.append(("Project 1 states (v5)", curves, 1.0))
    else:
        text += ["## Project 1 states: not found", ""]

    if plots:
        fig, axes = plt.subplots(1, len(plots), figsize=(6.5 * len(plots), 4), squeeze=False)
        for ax, (title, curves, step) in zip(axes[0], plots):
            for i, (lab, c) in enumerate(curves.items()):
                x = c["lag"] * step / 60
                ax.plot(x, c["copy_f1"], lw=1.4, color=f"C{i}", label=f"copy, {lab}")
                ax.plot(x, c["chance_f1"], lw=1, ls="--", color=f"C{i}", alpha=0.7)
            ax.set_xscale("log"); ax.set_xlabel("lag (minutes, log)"); ax.set_ylabel("macro-F1")
            ax.set_title(f"{title}: persistence (solid) vs within-viewer chance (dashed)", fontsize=9)
            ax.grid(alpha=0.3); ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"persistence.{ext}", dpi=200, bbox_inches="tight")
    (OUT / "states_diagnostic.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))
    print("\nwritten to", OUT)


if __name__ == "__main__":
    main()
