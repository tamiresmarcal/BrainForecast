"""Schematic of the LightGBM brain-state forecasting pipeline.

Describes notebooks/6-Forecast-LightGMB-v2.ipynb as implemented:
  * samples = 300-s dynamic-FC windows (stride 100 s, every third start missing
    -> mean step 150 s = 2.5 min)
  * features at t: brain-state lags 1..10, UMAP latents (10), rolling mean/SD
    of the latents over 10 samples (20), movie stimulus surprise/uncertainty (11)
  * target: ThresholdCluster_pca3_8 at t+h, h = 1..18, one model per h
  * per-subject forward split at 68/70/72 % of each subject's samples
  * LightGBM with early stopping on the last 20 % of training rows

Run:  python figures/lgbm_forecast_pipeline.py
Writes lgbm_forecast_pipeline.{pdf,svg,png} next to this script.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

plt.rcParams.update({
    "font.family": "Liberation Sans",
    "font.size": 7,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "axes.linewidth": 0.6,
})

# colours: estimator colours match the results figure
C_BOTH = "#3a78b5"   # brain dynamics + stimulus
C_BRAIN = "#e6832b"  # brain dynamics only
C_COPY = "#c43b3b"   # copy of last brain state
C_STIM = "#3c9638"   # stimulus only
C_LAG = "#b85a12"    # brain-state history (darker orange)
C_ROLL = "#f6c79c"   # rolling stats (lighter orange)
C_TGT = "#3b3b3b"
C_GREY = "#9a9a9a"
C_LIGHT = "#e9e9e9"
INK = "#222222"

OUT = Path(__file__).resolve().parent / "lgbm_forecast_pipeline"


def panel_label(x, y, letter, title):
    fig.text(x, y, letter, fontsize=10, fontweight="bold", ha="left",
             va="baseline", color=INK)
    fig.text(x + 0.025, y, title, fontsize=8, fontweight="bold", ha="left",
             va="baseline", color=INK)


def clean(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_yticks([])


# ---------------------------------------------------------------- layout
fig = plt.figure(figsize=(7.2, 8.0))
axA = fig.add_axes([0.06, 0.805, 0.54, 0.15])
axA_txt = fig.add_axes([0.63, 0.805, 0.35, 0.15]); axA_txt.axis("off")
axB = fig.add_axes([0.27, 0.475, 0.56, 0.235])
axC = fig.add_axes([0.14, 0.175, 0.43, 0.19])
axD = fig.add_axes([0.62, 0.03, 0.37, 0.365]); axD.axis("off")

# ================================================================ A: time grid
starts = [0, 100, 300, 400, 600, 700]
missing = [200, 500]
order = sorted(starts + missing)
for i, s in enumerate(order):
    y = len(order) - 1 - i
    if s in missing:
        axA.add_patch(Rectangle((s, y - 0.3), 300, 0.6, fill=False, ec=C_GREY,
                                lw=0.6, ls=(0, (2, 2))))
        axA.text(s + 310, y, "not computed", ha="left", va="center",
                 fontsize=5.3, color=C_GREY)
    else:
        axA.add_patch(Rectangle((s, y - 0.3), 300, 0.6, fc=C_BRAIN, ec="white",
                                lw=0.4, alpha=0.85))
        k = starts.index(s)
        axA.text(s + 310, y, f"sample {k}", ha="left", va="center",
                 fontsize=5.3, color=INK)
    axA.plot([s], [-1.0], marker="|", ms=4, mew=0.8,
             color=C_GREY if s in missing else INK, clip_on=False)
# step annotations between consecutive sample starts
for a, b in zip(starts[:-1], starts[1:]):
    axA.annotate("", xy=(b, -1.55), xytext=(a, -1.55),
                 arrowprops=dict(arrowstyle="->", lw=0.6, color=INK,
                                 shrinkA=0, shrinkB=0), annotation_clip=False)
    axA.text((a + b) / 2, -2.2, f"+{b - a}", ha="center", va="center",
             fontsize=5.5, color=INK)
axA.set_xlim(-20, 1130)
axA.set_ylim(-2.6, len(order) - 0.4)
axA.set_xticks(range(0, 1001, 300))
axA.tick_params(axis="x", length=2, pad=1, labelsize=6)
axA.set_xlabel("Movie time (s)", labelpad=1)
clean(axA)
axA.spines["bottom"].set_position(("data", -2.6))
panel_label(0.02, 0.97, "A", "One sample = one dynamic-FC window")

axA_txt.text(0, 0.98,
             "• Window length 300 s, stride 100 s;\n"
             "   every third start is missing\n"
             "   → steps alternate +100 / +200 s\n"
             "   → mean step = 150 s = 2.5 min\n\n"
             "• Brain features and stimulus features\n"
             "   are summarised over the same\n"
             "   window [t, t + 300 s)\n\n"
             "• Lags, rolling windows and horizons\n"
             "   are counted in samples, not seconds",
             va="top", ha="left", fontsize=6.6, color=INK, linespacing=1.25)

# ================================================================ B: features
XMIN, XMAX = -10, 18
tracks = [  # (label, n features, colour, kind)
    ("Brain-state history\ns(t−1) … s(t−10)", "10", C_LAG, "lags"),
    ("UMAP latents of dFC\n(2-D + 3-D + 5-D embeddings)", "10", C_BRAIN, "now"),
    ("Rolling mean & SD of the\nUMAP latents (window = 10)", "20", C_ROLL, "roll"),
    ("Movie stimulus at t: surprise /\nuncertainty (L1–L4, semantic,\nnarrative, audio)", "11", C_STIM, "now"),
    ("Target: brain state s(t + h)\n(8 states), h = 1 … 18", "", C_TGT, "target"),
]
ytr = {k: len(tracks) - 1 - i for i, k in enumerate(range(len(tracks)))}
axB.axvspan(XMIN - 0.5, 0.5, color="#f4f4f4", zorder=0)
axB.axvline(0.5, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=1)
axB.text(0.5, len(tracks) - 0.35, "information available at t  |  future ",
         ha="center", va="bottom", fontsize=6, color=INK)

for i, (lab, n, col, kind) in enumerate(tracks):
    y = ytr[i]
    if kind == "lags":
        for x in range(-10, 0):
            axB.add_patch(Rectangle((x - 0.42, y - 0.3), 0.84, 0.6, fc=col,
                                    ec="white", lw=0.4, zorder=2))
    elif kind == "now":
        axB.add_patch(Rectangle((0 - 0.42, y - 0.3), 0.84, 0.6, fc=col,
                                ec="white", lw=0.4, zorder=2))
    elif kind == "roll":
        axB.add_patch(Rectangle((-9 - 0.42, y - 0.22), 9.84, 0.44, fc=col,
                                ec=C_BRAIN, lw=0.6, zorder=2))
        axB.text(-4.5, y, "10 samples (t−9 … t) ≈ 25 min", ha="center",
                 va="center", fontsize=5.8, color=INK, zorder=3)
    elif kind == "target":
        for x in range(1, 19):
            axB.add_patch(Rectangle((x - 0.42, y - 0.3), 0.84, 0.6, fc="white",
                                    ec=col, lw=0.6, zorder=2))
        axB.add_patch(Rectangle((6 - 0.42, y - 0.3), 0.84, 0.6, fc=col,
                                ec=col, lw=0.6, zorder=3))
        axB.text(18.4, y + 0.42, "one model per horizon h (direct forecast)",
                 ha="right", va="bottom", fontsize=5.8, color=INK)
    axB.text(XMIN - 1.0, y, lab, ha="right", va="center", fontsize=6.4,
             color=INK, linespacing=1.1)
    if n:
        axB.text(1.0, y, n, ha="left", va="center", fontsize=6.4,
                 color=INK, fontweight="bold")

# arrows: features -> target, and the persistence baseline
axB.add_patch(FancyArrowPatch((0.6, 1.6), (5.6, ytr[4] + 0.32),
                              connectionstyle="arc3,rad=-0.3",
                              arrowstyle="-|>", mutation_scale=7, lw=0.8,
                              color=C_BOTH, zorder=4))
axB.text(5.0, 1.35, "LightGBM", fontsize=6.6, color=C_BOTH,
         fontweight="bold", ha="left")
axB.add_patch(FancyArrowPatch((-1, ytr[0] - 0.32), (6.4, ytr[4] + 0.34),
                              connectionstyle="arc3,rad=0.12",
                              arrowstyle="-|>", mutation_scale=7, lw=0.8,
                              ls=(0, (3, 2)), color=C_COPY, zorder=4))
axB.text(2.2, 3.35, "copy of last brain state:  ŝ(t + h) = s(t − 1)",
         fontsize=6.2, color=C_COPY, ha="left", va="center")

# feature-set braces on the right
def brace(y0, y1, x, text, col):
    axB.plot([x, x + 0.35, x + 0.35, x], [y0, y0, y1, y1], color=col, lw=0.9,
             clip_on=False)
    axB.text(x + 0.7, (y0 + y1) / 2, text, color=col, fontsize=6.4,
             fontweight="bold", va="center", ha="left", clip_on=False)

brace(ytr[2] - 0.35, ytr[0] + 0.35, XMAX + 0.9, "Brain dynamics\n40 features", C_BRAIN)
brace(ytr[3] - 0.35, ytr[3] + 0.35, XMAX + 0.9, "Stimulus\n11 features", C_STIM)

ticks = [-10, -5, -1, 0, 1, 4, 8, 12, 18]
axB.set_xticks(ticks)
axB.set_xticklabels(["t−10", "t−5", "t−1", "t", "+1", "+4", "+8", "+12", "+18"])
axB.tick_params(axis="x", length=2, pad=1, labelsize=6)
axB.set_xlim(XMIN - 0.6, XMAX + 0.6)
axB.set_ylim(-0.95, len(tracks) - 0.3)
clean(axB)
for h in (4, 8, 12, 18):
    axB.text(h, -1.55, f"{h * 2.5:g} min", ha="center", va="top", fontsize=5.6,
             color=C_GREY, clip_on=False)
axB.text(XMIN - 1.0, -1.25, "sample index (t = now)\nhorizon in minutes = h × 2.5",
         ha="right", va="center", fontsize=5.8, color=C_GREY)
panel_label(0.02, 0.745, "B", "Features at time t and forecast target")

# ================================================================ C: split
subjects = [  # (label, n samples, in inner-validation block)
    ("sub-a  (35 samples)", 35, False),
    ("sub-b  (44)", 44, False),
    ("…", None, False),
    ("sub-y  (50)", 50, True),
    ("sub-z  (58)", 58, True),
]
H_DEMO = 6
WARM = 9
for i, (lab, n, inval) in enumerate(subjects):
    y = len(subjects) - 1 - i
    axC.text(-1.5, y, lab, ha="right", va="center", fontsize=6.2, color=INK)
    if n is None:
        continue
    cut = int(0.70 * n)
    lo, hi = int(0.68 * n), int(0.72 * n)
    axC.add_patch(Rectangle((0, y - 0.3), WARM, 0.6, fc=C_LIGHT, ec="white",
                            lw=0.4, hatch="////"))
    axC.add_patch(Rectangle((WARM, y - 0.3), cut - WARM, 0.6,
                            fc="#7fa7cf" if inval else C_BOTH, ec="white", lw=0.4,
                            hatch="...." if inval else None))
    axC.add_patch(Rectangle((cut, y - 0.3), n - cut - H_DEMO, 0.6, fc=INK,
                            ec="white", lw=0.4))
    axC.add_patch(Rectangle((n - H_DEMO, y - 0.3), H_DEMO, 0.6, fc="white",
                            ec=INK, lw=0.5, hatch="xxxx"))
    axC.plot([lo, hi], [y + 0.42, y + 0.42], color=INK, lw=0.8)
    axC.plot([lo, lo], [y + 0.36, y + 0.48], color=INK, lw=0.8)
    axC.plot([hi, hi], [y + 0.36, y + 0.48], color=INK, lw=0.8)

axC.text(int(0.70 * 58), len(subjects) - 0.25,
         "split at 68 / 70 / 72 % of each\nsubject's samples (3 repeats)",
         ha="center", va="bottom", fontsize=5.8, color=INK)
axC.set_xlim(-0.5, 60)
axC.set_ylim(-1.0, len(subjects) + 0.3)
axC.set_xticks([0, 10, 20, 30, 40, 50, 58])
axC.tick_params(axis="x", length=2, pad=1, labelsize=6)
axC.set_xlabel("sample index within subject (time →)", labelpad=1)
clean(axC)
panel_label(0.02, 0.405, "C", "Forward split within each subject (85 subjects)")

legend_items = [
    (dict(fc=C_LIGHT, hatch="////", ec="white"), "warm-up: incomplete lag / rolling history (dropped)"),
    (dict(fc=C_BOTH, ec="white"), "training samples"),
    (dict(fc="#7fa7cf", hatch="....", ec="white"), "inner validation for early stopping:\nlast 20 % of training rows (subject block)"),
    (dict(fc=INK, ec="white"), "test samples (end of each session)"),
    (dict(fc="white", hatch="xxxx", ec=INK), "no target: t + h past end of session\n(drawn for h = 6; grows with h)"),
]
axL = fig.add_axes([0.03, 0.005, 0.56, 0.115]); axL.axis("off")
axL.set_xlim(0, 1); axL.set_ylim(0, 1)
slots = [(0.0, 0.88), (0.0, 0.62), (0.0, 0.30), (0.52, 0.88), (0.52, 0.50)]
for (kw, text), (lx, ly) in zip(legend_items, slots):
    axL.add_patch(Rectangle((lx, ly - 0.09), 0.04, 0.18, lw=0.5, **kw))
    axL.text(lx + 0.055, ly, text, fontsize=5.9, va="center", ha="left",
             color=INK, linespacing=1.05)

# ================================================================ D: estimators
panel_label(0.60, 0.405, "D", "Estimators and evaluation")
rows = [
    (C_BOTH, "Brain dynamics + stimulus", "LightGBM · 51 features"),
    (C_BRAIN, "Brain dynamics only", "LightGBM · 40 features"),
    (C_STIM, "Stimulus only", "LightGBM · 11 features"),
    (C_COPY, "Copy of last brain state", "no model · ŝ(t + h) = s(t − 1)"),
]
y0 = 0.90
for j, (col, name, desc) in enumerate(rows):
    yy = y0 - 0.105 * j
    axD.plot([0.0, 0.07], [yy, yy], color=col, lw=2.0, transform=axD.transAxes,
             solid_capstyle="butt")
    axD.text(0.10, yy + 0.012, name, transform=axD.transAxes, fontsize=6.8,
             fontweight="bold", color=col, va="bottom")
    axD.text(0.10, yy - 0.008, desc, transform=axD.transAxes, fontsize=6.0,
             color=INK, va="top")

axD.text(0.0, 0.50,
         "LightGBM classifier\n"
         "  300 trees, learning rate 0.05, 31 leaves;\n"
         "  early stopping after 20 rounds (multi-logloss)\n\n"
         "Runs\n"
         "  18 horizons × 3 split fractions = 54 per estimator\n\n"
         "Score\n"
         "  macro-F1 over the 8 brain states, on test samples\n"
         "  curve = mean ± SD across the 3 split fractions\n\n"
         "Test samples shrink as h grows (t + h must exist);\n"
         "at long horizons only the longest movies remain.",
         transform=axD.transAxes, fontsize=6.2, va="top", ha="left",
         color=INK, linespacing=1.22)

for ext, kw in (("pdf", {}), ("svg", {}), ("png", {"dpi": 400})):
    fig.savefig(f"{OUT}.{ext}", **kw)
print("wrote", OUT.with_suffix(".pdf"))
