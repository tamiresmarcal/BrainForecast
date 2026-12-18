#!/usr/bin/env python3
"""Text summary of the LightGBM forecast runs (v3-v6) for diagnosis.

Reads outputs/forecast_lgbm_<version>/ and writes figures/lgbm_<version>/results_summary.md
(small, tracked by git), and prints it.

    python3 scripts/summarize_lgbm_results.py            # every version found
    python3 scripts/summarize_lgbm_results.py v4 v5

Columns of the wide tables are forecast horizons in minutes. Environment overrides:
BRAINFORECAST_OUT_<VERSION> (results folder) and BRAINFORECAST_FIGS_<VERSION> (where the
summary is written).
"""
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))

MAIN = ["Brain dynamics + stimulus", "Brain dynamics only", "Stimulus only",
        "Copy of current brain state", "Copy of dominant recent state", "Autoregressive (state history)",
        "Brain dynamics + stimulus at t only", "Brain dynamics + stimulus at t+h only",
        "Brain dynamics + film and elapsed time", "Brain dynamics + time-shifted stimulus",
        "Brain dynamics + stimulus of another film"]
SHORT = {"Brain dynamics + stimulus": "BD+stim", "Brain dynamics only": "BD",
         "Stimulus only": "stim", "Copy of current brain state": "copy s(t)",
         "Autoregressive (state history)": "AR", "Copy of dominant recent state": "copy mode",
         "Brain dynamics + stimulus at t only": "BD+stim(t)",
         "Brain dynamics + stimulus at t+h only": "BD+stim(t+h)",
         "Brain dynamics + film and elapsed time": "BD+film/time",
         "Brain dynamics + time-shifted stimulus": "BD+shifted stim",
         "Brain dynamics + stimulus of another film": "BD+other film"}


def short(v):
    return SHORT.get(v, v.replace("Full without ", "−"))


def md(df, floatfmt="{:.3f}"):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda x: "" if pd.isna(x) else floatfmt.format(x))
    df = df.reset_index()
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(map(str, r)) + " |" for r in df.astype(str).to_numpy()]
    return "\n".join([head, sep, *rows])


def wide(d, index, value, minutes):
    t = d.pivot_table(index=index, columns="h", values=value, aggfunc="mean")
    t.columns = [f"{minutes.get(h, h):g}" for h in t.columns]
    return t


def sig(delta, lo, hi):
    mark = "*" if lo > 0 else ("−" if hi < 0 else "")
    return f"{delta:+.3f}{mark}"


# ------------------------------------------------------------------------------ v4 / v5
def summarize_design(version, out_dir):
    L = [f"# LightGBM forecast {version}: results summary", "",
         f"Source: `{out_dir}`", ""]
    runs = sorted(out_dir.glob("tasks_*/config.json"), key=lambda p: p.stat().st_mtime)
    if runs:
        cfg = json.loads(runs[-1].read_text())
        keep = ["TARGET", "HORIZONS", "SCHEMES", "STATE_LAGS", "OCC_WINDOWS", "ROLL_WINDOWS",
                "ANCHOR_STRIDE", "STIM_TIMES", "STIM_WINDOWS_T", "STIM_WINDOW_H", "TARGET_STIM_LAG",
                "STIM_PCA_PER_STREAM", "EMBARGO", "TIME_FRACS", "N_FOLDS", "VAL_FRAC", "MIN_TEST_MOVIES",
                "H_COMMON", "LATENT_PREFIXES", "COVARIATES", "LGBM_PARAMS"]
        L += [f"Run `{runs[-1].parent.name}` ({len(runs)} config folder(s) found)", "", "```"]
        L += [f"{k:20s} {cfg[k]}" for k in keep if k in cfg] + ["```", ""]
    for f in sorted(out_dir.glob("slurm_usage_*.txt"))[-1:]:
        txt = f.read_text()
        keep = [l for l in txt.splitlines() if any(k in l for k in
                ("CPU Efficiency", "Memory Utilized", "Memory Efficiency", "Job Wall-clock", "State"))]
        L += ["SLURM (" + f.name + "):", "```", *keep[:8], "```", ""]

    cov = pd.read_csv(out_dir / "coverage.csv")
    minutes = dict(zip(cov["h"], cov["minutes"]))
    schemes = list(dict.fromkeys(cov["scheme"]))
    L += ["## 1. Test coverage (before fitting)", ""]
    for s in schemes:
        c = cov[cov["scheme"] == s].set_index("h")[["n_test_min", "n_test_max", "test_movies_min", "n_train_min"]].T
        c.columns = [f"{minutes[h]:g}" for h in c.columns]
        L += [f"**{s}**", "", md(c, "{:.0f}"), ""]

    met = pd.read_csv(out_dir / "metrics_all_anchors.csv")
    L += ["## 2. Macro-F1, all test anchors (mean over split points)", "",
          "`chance` is that of BD+stim; `n_test` its test anchors.", ""]
    for s in schemes:
        d = met[met["scheme"] == s]
        t = wide(d[d["variant"].isin(MAIN)], "variant", "f1", minutes)
        t = t.reindex([v for v in MAIN if v in t.index]); t.index = t.index.map(short)
        full = d[d["variant"] == "Brain dynamics + stimulus"]
        for lab, col in (("chance", "chance"), ("n_test", "n_test")):
            r = wide(full, "variant", col, minutes); r.index = [lab]
            t = pd.concat([t, r])
        L += [f"**{s}**", "", md(t), ""]

    p = out_dir / "summary_common_anchors.csv"
    if p.exists():
        com = pd.read_csv(p)
        L += ["## 3. Macro-F1 on common anchors (identical test rows at every horizon shown)", ""]
        for s in schemes:
            d = com[com["scheme"] == s]
            if d.empty:
                L += [f"**{s}**: no common anchors", ""]; continue
            t = wide(d[d["variant"].isin(MAIN)], "variant", "f1", minutes)
            t = t.reindex([v for v in MAIN if v in t.index]); t.index = t.index.map(short)
            full = d[d["variant"] == "Brain dynamics + stimulus"]
            for lab, col in (("chance", "chance"), ("n_test", "n_test")):
                r = wide(full, "variant", col, minutes); r.index = [lab]
                t = pd.concat([t, r])
            L += [f"**{s}**", "", md(t), ""]

    p = out_dir / "bootstrap_deltas.csv"
    if p.exists():
        bd = pd.read_csv(p)
        bd["txt"] = [sig(a, b, c) for a, b, c in bd[["delta", "lo", "hi"]].to_numpy()]
        L += ["## 4. Paired bootstrap Δ macro-F1 (`*` 95 % CI above 0, `−` below 0)", ""]
        for s in schemes:
            d = bd[bd["scheme"] == s]
            t = d.pivot_table(index="comparison", columns="h", values="txt", aggfunc="first")
            t.columns = [f"{minutes[h]:g}" for h in t.columns]
            t.index = [" − ".join(short(x.strip()) for x in i.split("  −  ")) for i in t.index]
            L += [f"**{s}**", "", md(t), ""]

    p = out_dir / "per_film.csv"
    if p.exists():
        pf = pd.read_csv(p)
        L += ["## 5. Per film: macro-F1 gain BD+stim − BD (n = test anchors of BD)", ""]
        for s in schemes:
            d = pf[pf["scheme"] == s]
            a = d[d["variant"] == "Brain dynamics + stimulus"].set_index(["movie", "h"])["f1"]
            b = d[d["variant"] == "Brain dynamics only"].set_index(["movie", "h"])
            g = (a - b["f1"]).unstack("h")
            n = b["n_test"].unstack("h").reindex_like(g)
            t = pd.DataFrame({f"{minutes[h]:g}": [("" if pd.isna(x) else f"{x:+.2f} ({int(k)})")
                                                   for x, k in zip(g[h], n[h].fillna(0))]
                              for h in g.columns}, index=g.index)
            pos = (g > 0).sum(); tot = g.notna().sum()
            t.loc["films with gain > 0"] = [f"{int(pos[h])}/{int(tot[h])}" for h in g.columns]
            L += [f"**{s}**", "", md(t), ""]
        L += ["Macro-F1 per film of BD+stim (all anchors):", ""]
        for s in schemes:
            d = pf[(pf["scheme"] == s) & (pf["variant"] == "Brain dynamics + stimulus")]
            t = d.pivot_table(index="movie", columns="h", values="f1")
            t.columns = [f"{minutes[h]:g}" for h in t.columns]
            L += [f"**{s}**", "", md(t, "{:.2f}"), ""]

    p = out_dir / "leave_one_family_out.csv"
    if p.exists():
        lo = pd.read_csv(p)
        L += ["## 6. Leave one family out: loss of macro-F1 vs full model (positive = family helps)", ""]
        for s in schemes:
            d = lo[lo["scheme"] == s]
            t = wide(d, "family", "loss", minutes)
            L += [f"**{s}**", "", md(t), ""]

    p = out_dir / "results.pkl"
    if p.exists():
        import forecast_lgbm as fl
        res = pickle.loads(p.read_bytes())["results"]
        pooled = fl.collect(res)
        rows = []
        for (s, rep, h, v), (codes, C) in pooled.items():
            M = C.sum(axis=0)
            true, pred = M.sum(axis=1), M.sum(axis=0)
            rows.append({"scheme": s, "rep": rep, "h": h, "variant": v,
                         "pred_states": int((pred > 0).sum()), "pred_top": pred.max() / pred.sum(),
                         "true_states": int((true > 0).sum()), "true_top": true.max() / true.sum(),
                         "true_top_state": int(true.argmax()), "acc": np.trace(M) / M.sum()})
        dg = pd.DataFrame(rows)
        L += ["## 7. Collapse check: states forecast / share of the most forecast state", "",
              "`k / p%`: k distinct states forecast, p % of forecasts in the most common one. "
              "Row `truth`: the same for the true states (test-set composition).", ""]
        for s in schemes:
            d = dg[(dg["scheme"] == s) & (dg["rep"] == dg[dg["scheme"] == s]["rep"].min())]
            d = d.assign(txt=[f"{int(k)} / {100 * t:.0f}%" for k, t in d[["pred_states", "pred_top"]].to_numpy()])
            t = d[d["variant"].isin(MAIN)].pivot_table(index="variant", columns="h", values="txt", aggfunc="first")
            t = t.reindex([v for v in MAIN if v in t.index]); t.index = t.index.map(short)
            tr = d[d["variant"] == "Brain dynamics + stimulus"].set_index("h")
            t.loc["truth"] = [f"{tr.loc[h, 'true_states']} / {100 * tr.loc[h, 'true_top']:.0f}% (s{tr.loc[h, 'true_top_state']})"
                              for h in t.columns]
            t.columns = [f"{minutes[h]:g}" for h in t.columns]
            L += [f"**{s}** (split rep {d['rep'].min()})", "", md(t), ""]
    return "\n".join(L)


# ------------------------------------------------------------------------------ v3
def summarize_v3(out_dir):
    L = ["# LightGBM forecast v3: results summary", "", f"Source: `{out_dir}`", ""]
    mean = pd.read_csv(out_dir / "f1_mean.csv", index_col=0)
    sd = pd.read_csv(out_dir / "f1_sd.csv", index_col=0)
    cov = pd.read_csv(out_dir / "coverage.csv", header=[0, 1], index_col=0)
    step = cov[("minutes", "Unnamed: 1_level_1")] if ("minutes", "Unnamed: 1_level_1") in cov else None
    t = pd.DataFrame({c: [("" if pd.isna(m) else f"{m:.3f} ± {s:.3f}") for m, s in zip(mean[c], sd[c])]
                      for c in mean.columns}, index=mean.index).T
    if step is not None:
        t.columns = [f"{step.loc[h]:.1f}" if h in step.index else h for h in t.columns]
    L += ["## Macro-F1 (mean ± SD over split points); columns = minutes", "", md(t), ""]
    cov.columns = [f"{a} {b}".replace("Unnamed: 1_level_1", "").strip() for a, b in cov.columns]
    L += ["## Coverage", "", md(cov.dropna(how="all"), "{:.1f}"), ""]
    return "\n".join(L)


def main(versions):
    for v in versions:
        out_dir = Path(os.environ.get(f"BRAINFORECAST_OUT_{v.upper()}", REPO / "outputs" / f"forecast_lgbm_{v}"))
        fig_dir = Path(os.environ.get(f"BRAINFORECAST_FIGS_{v.upper()}", REPO / "figures" / f"lgbm_{v}"))
        if not (out_dir / "coverage.csv").exists():
            print(f"[{v}] no results in {out_dir}, skipped"); continue
        text = summarize_v3(out_dir) if v == "v3" else summarize_design(v, out_dir)
        fig_dir.mkdir(parents=True, exist_ok=True)
        (fig_dir / "results_summary.md").write_text(text + "\n")
        print(text); print(f"\n[{v}] written to {fig_dir / 'results_summary.md'}\n")


if __name__ == "__main__":
    main(sys.argv[1:] or ["v3", "v4", "v5", "v6"])
