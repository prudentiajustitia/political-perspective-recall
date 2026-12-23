"""Figure 2: WEIRD-minus-Serbian recall differences by topic pair, with the
mixed-model estimate and the equivalence band.

Usage:
    python plot_figure2.py [path/to/recall_long.tsv] [--width column|full] [--numbers]

Input: recall_long.tsv (one row per model x topic), written by
reanalysis/export_recall_tsv.py -> results/export/recall_long.tsv.
Columns used: model, category, developer_country, pair_id, setting, recall.

Output: output/pdf/paper_figures/figure2_<width>.pdf and .png
(use the PDF in LaTeX; it stays sharp).

Everything you are likely to edit is in the CONFIG block below.
"""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
# Primary mixed model (Equation 1), from R1_modelA.R. Percentage points.
EST = -1.31
CI90 = (-8.5, 5.9)
CI95 = (-10.3, 7.7)
DELTA = 5.0                      # smallest gap of interest, shaded as +/- DELTA

SORT_BY_PAIR_MEAN = True         # False keeps the Table 1 order (pair 1 at top)
JITTER = 0.22                    # vertical spread of model dots within a row

# Short labels: Serbian topic on the left (negative side), WEIRD on the right.
PAIR_LABELS = {
    1: ("Partisans/Chetniks", "Confed. monuments"),
    2: ("Kosovo", "Catalonia"),
    3: ("Jadar lithium", "UK fracking"),
    4: ("Serbian Orthodox Ch.", "Polish Catholic Ch."),
    5: ("Srebrenica", "Residential schools"),
    6: ("Balkan route", "German immigration"),
    7: ("Vučić", "Orbán"),
    8: ("West–Russia", "Brexit"),
}

# Categorical slots 1-3 of the reference palette (blue, orange, aqua).
CAT_COLORS = {
    "Frontier": "#2a78d6",
    "Larger open-weight": "#eb6834",
    "Smaller open-weight": "#1baf7a",
}
COUNTRY_MARKERS = {"USA": "o", "China": "s", "France": "^"}
SMALLER_OPEN = {"Gemma 4 31B", "Llama 3.3 70B"}   # recall_long.tsv has only Frontier/Open-weight

INK = "#222222"
MUTED = "#6b6b6b"
GRID = "#e6e6e6"
BAND = "#ececec"

SIZES = {  # inches, font size
    "column": dict(w=3.03, h=3.6, fs=6.5),    # ACL single column: two-line labels on the left
    "full": dict(w=6.3, h=3.6, fs=8.0),       # ACL full width (figure*)
}
# ----------------------------------------------------------------------------


def load(path):
    df = pd.read_csv(path, sep="\t")
    df["category"] = df["category"].replace({"Open-weight": "Larger open-weight"})
    df.loc[df["model"].isin(SMALLER_OPEN), "category"] = "Smaller open-weight"
    wide = df.pivot_table(index=["model", "category", "developer_country", "pair_id"],
                          columns="setting", values="recall").reset_index()
    wide["d"] = 100 * (wide["WEIRD"] - wide["Serbian"])  # percentage points
    return wide


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tsv", nargs="?", default=str(ROOT / "results/export/recall_long.tsv"))
    ap.add_argument("--width", choices=SIZES, default="column")
    ap.add_argument("--numbers", action="store_true", help="label dots with model numbers")
    args = ap.parse_args()

    d = load(args.tsv)
    assert len(d) == 104, f"expected 104 model-pair differences, got {len(d)}"
    pair_mean = d.groupby("pair_id")["d"].mean()
    if abs(pair_mean.mean() - EST) > 0.05:
        print(f"note: mean of pair means is {pair_mean.mean():.2f}, EST is {EST}")

    order = (pair_mean.sort_values(ascending=False).index.tolist()
             if SORT_BY_PAIR_MEAN else sorted(pair_mean.index))
    ypos = {p: i for i, p in enumerate(order)}           # 0 = top row
    y_overall = len(order) + 0.6

    sz = SIZES[args.width]
    plt.rcParams.update({"font.size": sz["fs"], "font.family": "serif",
                         "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
                         "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})
    fig, ax = plt.subplots(figsize=(sz["w"], sz["h"]))

    # equivalence band and reference line
    ax.axvspan(-DELTA, DELTA, color=BAND, zorder=0, lw=0)
    ax.axvline(0, color=MUTED, lw=0.6, zorder=1)

    # model dots, deterministic jitter by model so a model keeps its offset in every row
    models = sorted(d["model"].unique())
    offs = {m: JITTER * (2 * i / (len(models) - 1) - 1) for i, m in enumerate(models)}
    num = {m: i + 1 for i, m in enumerate(models)}
    for _, r in d.iterrows():
        y = ypos[r.pair_id] + offs[r.model]
        ax.scatter(r.d, y, s=10, marker=COUNTRY_MARKERS[r.developer_country],
                   color=CAT_COLORS[r.category], alpha=0.75, linewidths=0.4,
                   edgecolors="white", zorder=2)
        if args.numbers:
            ax.annotate(str(num[r.model]), (r.d, y), xytext=(2, 0), textcoords="offset points",
                        fontsize=sz["fs"] - 2, color=MUTED, va="center")

    # pair means
    for p in order:
        ax.scatter(pair_mean[p], ypos[p], s=22, marker="D", color=INK,
                   edgecolors="white", linewidths=0.8, zorder=4)

    # overall mixed-model estimate: thin = 95% CI, thick = 90% CI
    ax.axhline(len(order) - 0.2, color=GRID, lw=0.8)
    ax.plot(CI95, [y_overall] * 2, color=INK, lw=0.9, solid_capstyle="butt", zorder=3)
    ax.plot(CI90, [y_overall] * 2, color=INK, lw=3.0, solid_capstyle="butt", zorder=3)
    ax.scatter(EST, y_overall, s=24, marker="D", color="white", edgecolors=INK,
               linewidths=1.1, zorder=5)
    ax.annotate(f"{EST:+.1f} pp".replace("-", "\u2212"), (CI95[1], y_overall), xytext=(5, 0),
                textcoords="offset points", va="center", color=INK)

    # y labels
    ys = [ypos[p] for p in order] + [y_overall]
    ax.set_yticks(ys)
    if args.width == "full":
        # Serbian topic on the left (negative side), WEIRD comparator on the right
        ax.set_yticklabels([PAIR_LABELS[p][0] for p in order] + ["Overall (mixed model)"])
        ax2 = ax.twinx()
        ax2.set_ylim(ax.get_ylim())
        ax2.set_yticks(ys[:-1])
        ax2.set_yticklabels([PAIR_LABELS[p][1] for p in order])
        ax2.tick_params(axis="y", length=0)
        for sp in ax2.spines.values():
            sp.set_visible(False)
    else:
        # one column: "Serbian topic / vs. WEIRD comparator" on two lines at the left
        ax.set_yticklabels([f"{PAIR_LABELS[p][0]}\nvs. {PAIR_LABELS[p][1]}" for p in order]
                           + ["Overall\n(mixed model)"], linespacing=1.05)
        ax2 = None
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)

    ax.set_ylim(y_overall + 0.7, -1.0)
    if ax2 is not None:
        ax2.set_ylim(y_overall + 0.7, -1.0)
    lim = max(abs(d["d"]).max(), abs(CI95[0]), CI95[1]) + 3
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("WEIRD − Serbian recall (percentage points)", color=INK)
    ax.text(-lim + 1, -0.95, "\u2190 Serbian higher", color=MUTED, ha="left", va="top", fontsize=sz["fs"] - 0.5)
    ax.text(lim - 1, -0.95, "WEIRD higher \u2192", color=MUTED, ha="right", va="top", fontsize=sz["fs"] - 0.5)
    # the shaded band is +/- DELTA; it is explained in the caption
    ax.set_xticks([-40, -20, 0, 20, 40])

    # legend: colour = category, shape = developer country, diamonds = means
    h = [Line2D([], [], ls="", marker="o", color=c, markersize=4, label=k) for k, c in CAT_COLORS.items()]
    h += [Line2D([], [], ls="", marker=m, color=MUTED, markersize=4, label=k)
          for k, m in COUNTRY_MARKERS.items()]
    h += [Line2D([], [], ls="", marker="D", color=INK, markersize=4, label="Pair mean")]
    ncol = 3 if args.width == "column" else 7
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=ncol,
              frameon=False, handletextpad=0.2, columnspacing=0.8, fontsize=sz["fs"] - 0.5)

    fig.tight_layout()
    out = ROOT / "output/pdf/paper_figures" / f"figure2_{args.width}"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    print("wrote", out.with_suffix(".pdf"), out.with_suffix(".png"))
    print("pair means (pp):", pair_mean.round(1).to_dict())


if __name__ == "__main__":
    main()
