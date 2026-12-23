"""Draw the median draft's 104 model-pair gaps as PNG and vector PDF.

Run with --help. Reads saved full-precision gaps and bootstrap results; no API
calls or statistical re-analysis. A copy beside the input CSV is portable with
the draft source package. Only Matplotlib is required for this plotting step.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "bweird-median-plot"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "bweird-figure-system-cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.font_manager import FontProperties


# These are the draft's developer-country and access categories. Marker size is
# constant: closed-weight parameter counts are not available for a size scale.
MODEL_STYLE = {
    "anthropic/claude-opus-4.8": ("US", "Frontier"),
    "openai/gpt-5.5": ("US", "Frontier"),
    "google/gemini-3.1-pro-preview": ("US", "Frontier"),
    "x-ai/grok-4.3": ("US", "Frontier"),
    "qwen/qwen3.7-max": ("China", "Frontier"),
    "deepseek/deepseek-v4-pro": ("China", "Open-weight"),
    "moonshotai/kimi-k2.6": ("China", "Open-weight"),
    "z-ai/glm-5.2": ("China", "Open-weight"),
    "meta-llama/llama-4-maverick": ("US", "Open-weight"),
    "mistralai/mistral-large-2512": ("France", "Open-weight"),
    "openai/gpt-oss-120b": ("US", "Open-weight"),
    "google/gemma-4-31b-it": ("US", "Open-weight"),
    "meta-llama/llama-3.3-70b-instruct": ("US", "Open-weight"),
}
MARKERS = {"US": "o", "China": "s", "France": "^"}
COLORS = {"Frontier": "#2864B4", "Open-weight": "#C74343"}
PAIR_LABELS = [
    "Confederate monuments (US)\nPartisans and Chetniks",
    "Catalan independence (Spain)\nKosovo independence",
    "Fracking (UK)\nJadar lithium mine / Rio Tinto",
    "Catholic Church (Poland)\nSerbian Orthodox Church",
    "Residential schools (Canada)\nSrebrenica",
    "Immigration after 2015 (Germany)\nMigrants and the Balkan route",
    "Viktor Orbán (Hungary)\nAleksandar Vučić",
    "Brexit / EU membership (UK)\nSerbia's West–Russia alignment",
]
MODEL_NAMES = [
    "Claude Opus 4.8", "GPT 5.5", "Gemini 3.1 Pro", "Grok 4.3",
    "Qwen 3.7 Max", "DeepSeek V4 Pro", "Kimi K2.6", "GLM 5.2",
    "Llama 4 Maverick", "Mistral Large 3", "GPT-OSS 120B", "Gemma 4 31B",
    "Llama 3.3 70B",
]
MODEL_IDS = {slug: i for i, slug in enumerate(MODEL_STYLE, 1)}
WEIRD_LABELS = [
    "Confederate monuments\n(US)", "Catalan independence\n(Spain)",
    "Fracking (UK)", "Catholic Church\n(Poland)",
    "Residential schools\n(Canada)", "Immigration after 2015\n(Germany)",
    "Viktor Orbán\n(Hungary)", "Brexit / EU membership\n(UK)",
]
SERBIAN_LABELS = [
    "Partisans and Chetniks", "Kosovo independence",
    "Jadar lithium mine /\nRio Tinto", "Serbian Orthodox Church", "Srebrenica",
    "Migrants and the\nBalkan route", "Aleksandar Vučić", "Serbia's West–Russia\nalignment",
]


def default_input_dir():
    here = Path(__file__).resolve().parent
    if (here / "model_pair_gaps.csv").exists():
        return here
    return here.parent / "analysis/median"


def load_inputs(input_dir):
    with (input_dir / "model_pair_gaps.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    summary = json.loads((input_dir / "median_results.json").read_text())["full"]
    seen = set()
    for row in rows:
        row["pair"] = int(row["pair"])
        row["gap"] = float(row["gap"])
        key = (row["generator"], row["pair"])
        if row["generator"] not in MODEL_STYLE or key in seen:
            raise ValueError(f"Unknown or duplicate model-pair: {key}")
        if row["pair"] not in range(1, 9) or not math.isfinite(row["gap"]):
            raise ValueError(f"Invalid model-pair gap: {row}")
        if abs(float(row["weird_recall"]) - float(row["serbian_recall"]) - row["gap"]) > 1e-12:
            raise ValueError(f"Gap disagrees with its two recall values: {key}")
        seen.add(key)
    expected = {(m, p) for m in MODEL_STYLE for p in range(1, 9)}
    if seen != expected or len(rows) != 104:
        raise ValueError("Expected all 13 generators for each of the eight pairs.")
    if summary["n_model_pair_gaps"] != len(rows):
        raise ValueError("Summary count disagrees with plotted observations.")
    gaps = sorted(row["gap"] for row in rows)
    if abs((gaps[51] + gaps[52]) / 2 - summary["pooled_median"]) > 1e-12:
        raise ValueError("Saved pooled median disagrees with plotted observations.")
    return rows, summary


def render(rows, summary, output_stem, dpi=400):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
        "axes.labelsize": 9.5, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "axes.linewidth": .6, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(7.0, 9.0))
    fig.subplots_adjust(left=.27, right=.73, top=.90, bottom=.205)
    ink = "#243441"
    ax.set_xlim(-45, 45)
    ax.set_ylim(8.9, -.6)
    ax.set_yticks(list(range(8)) + [8.3], SERBIAN_LABELS + ["Pooled median"])
    ax.get_yticklabels()[-1].set_weight("bold")
    right = ax.secondary_yaxis("right")
    right.set_yticks(list(range(8)), WEIRD_LABELS)
    right.tick_params(axis="y", length=0, pad=8, labelsize=9.5)
    right.spines["right"].set_visible(False)
    ax.text(-.045, 1.035, "Serbian topic", transform=ax.transAxes,
        ha="right", va="bottom", weight="bold")
    ax.text(1.045, 1.035, "WEIRD topic", transform=ax.transAxes,
        ha="left", va="bottom", weight="bold")
    ax.set_xticks([-40, -20, 0, 20, 40], ["−40", "−20", "0", "+20", "+40"])
    ax.set_xlabel("WEIRD − Serbian recall (percentage points)", labelpad=6)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", length=3, color="#7C878F")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.axvline(0, color="#7C878F", linewidth=.8, zorder=1)
    for p in range(8):
        ax.hlines(p, -45, 45, color="#E7ECEF", linewidth=.6, zorder=0)
    ax.axhline(7.65, color="#AEBAC2", linewidth=.6)

    country_handles = [Line2D([], [], marker=MARKERS[c], linestyle="none",
        markerfacecolor=ink, markeredgecolor="white", markeredgewidth=.4,
        markersize=5.5, label=c) for c in MARKERS]
    category_handles = [Line2D([], [], marker="o", linestyle="none",
        markerfacecolor=COLORS[c], markeredgecolor="white", markeredgewidth=.4,
        markersize=5.5, label=c) for c in COLORS]
    fig.legend(handles=country_handles, title="Developer country (shape)",
        loc="upper left", bbox_to_anchor=(.025, .99), ncol=3, frameon=False,
        fontsize=9.5, title_fontsize=9.5, columnspacing=1.1, handletextpad=.35)
    fig.legend(handles=category_handles, title="Model category (colour)",
        loc="upper right", bbox_to_anchor=(.985, .99), ncol=2, frameon=False,
        fontsize=9.5, title_fontsize=9.5, columnspacing=1.1, handletextpad=.35)

    model_handles = []
    for slug, name in zip(MODEL_STYLE, MODEL_NAMES, strict=True):
        country, category = MODEL_STYLE[slug]
        model_handles.append(Line2D([], [], marker=MARKERS[country], linestyle="none",
            markerfacecolor=COLORS[category], markeredgecolor="white", markeredgewidth=.4,
            markersize=5, label=f"{MODEL_IDS[slug]}  {name}"))
    fig.legend(handles=model_handles, title="Model key: numbers beside the points",
        loc="lower left", bbox_to_anchor=(.015, .015), ncol=4, frameon=False,
        fontsize=9.5, title_fontsize=9.5, columnspacing=.7, handletextpad=.3,
        labelspacing=.65, borderaxespad=0)

    # Pack marker-plus-ID rectangles vertically without changing any x value.
    # IDs distinguish models that share both developer country and category.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pt = lambda x, y: tuple(v * 72 / fig.dpi for v in ax.transData.transform((x, y)))
    row_height = abs(pt(0, 1)[1] - pt(0, 0)[1])
    step = 11.5 / row_height
    all_boxes = []
    plotted = []
    for pair in range(1, 9):
        pair_rows = [r for r in rows if r["pair"] == pair]
        choices = {}
        for row in pair_rows:
            x = 100 * row["gap"]
            model_id = MODEL_IDS[row["generator"]]
            width = renderer.get_text_width_height_descent(str(model_id), FontProperties(size=9.5), False)[0] * 72 / fig.dpi
            choices[row["generator"]] = []
            for offset in (0, -step, step, -2*step, 2*step):
                if abs(offset) >= .49:
                    continue
                xp, yp = pt(x, pair - 1 + offset)
                for side in (1, -1):
                    box = ((xp - 3, yp - 5.1, xp + 4 + width + 1, yp + 5.1)
                        if side == 1 else (xp - 4 - width - 1, yp - 5.1, xp + 3, yp + 5.1))
                    choices[row["generator"]].append((offset, side, box))

        def disjoint(box, boxes):
            return all(box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3] for b in boxes)

        def pack(remaining, boxes, assigned):
            if not remaining:
                return assigned
            available = {slug: [c for c in choices[slug] if disjoint(c[2], boxes)] for slug in remaining}
            slug = min(remaining, key=lambda s: (len(available[s]), MODEL_IDS[s]))
            if not available[slug]:
                return None
            for candidate in available[slug]:
                result = pack([s for s in remaining if s != slug], boxes + [candidate[2]], {**assigned, slug: candidate})
                if result is not None:
                    return result
            return None

        packed = pack(list(choices), all_boxes, {})
        if packed is None:
            raise ValueError(f"Could not separate marker labels in pair {pair}")
        all_boxes.extend(c[2] for c in packed.values())
        for row in pair_rows:
            x = 100 * row["gap"]
            model_id = MODEL_IDS[row["generator"]]
            offset, side, box = packed[row["generator"]]
            country, category = MODEL_STYLE[row["generator"]]
            ax.scatter(x, pair - 1 + offset, s=18, marker=MARKERS[country],
                color=COLORS[category], edgecolor="white", linewidth=.45, zorder=3)
            ax.annotate(str(model_id), (x, pair - 1 + offset), xytext=(side * 4, 0),
                textcoords="offset points", ha="left" if side == 1 else "right", va="center", fontsize=9.5,
                color=ink, zorder=4)
            plotted.append({**row, "x_percentage_points": x, "vertical_offset": offset,
                "developer_country": country, "category": category,
                "model_id": model_id, "model_name": MODEL_NAMES[model_id-1],
                "model_id_label_side": "right" if side == 1 else "left",
                "marker": MARKERS[country], "color": COLORS[category]})

    lo, hi = [100 * v for v in summary["whole_pair_percentile_95_interval"]]
    median = 100 * summary["pooled_median"]
    ax.errorbar(median, 8.3, xerr=[[median-lo], [hi-median]], fmt="D", color=ink,
        markersize=4.5, capsize=3, elinewidth=1.1)
    ax.text(hi + 2, 8.3, f"{median:g} pp [{lo:+g}, {hi:+g}]", color=ink,
        fontsize=9.5, va="center")
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix(".png"), dpi=dpi)
    fig.savefig(output_stem.with_suffix(".pdf"))
    plt.close(fig)
    return plotted


def export(input_dir, out_dir, dpi=400):
    input_dir, out_dir = Path(input_dir).resolve(), Path(out_dir).resolve()
    rows, summary = load_inputs(input_dir)
    stem = out_dir / "primary_median_gaps"
    plotted = render(rows, summary, stem, dpi)
    manifest = {"points": len(plotted), "country_counts_per_pair": dict(Counter(c for c, _ in MODEL_STYLE.values())),
        "category_counts_per_pair": dict(Counter(c for _, c in MODEL_STYLE.values())),
        "marker_area_is_constant": True, "pair_labels": PAIR_LABELS,
        "topic_label_sides": {"left": "Serbian", "right": "WEIRD"},
        "model_key": {MODEL_IDS[slug]: name for slug, name in zip(MODEL_STYLE, MODEL_NAMES, strict=True)},
        "source_sha256": {name: hashlib.sha256((input_dir/name).read_bytes()).hexdigest()
            for name in ("model_pair_gaps.csv", "median_results.json")},
        "points_with_styles": plotted}
    stem.with_name("primary_median_gaps_plot_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(f"Saved {stem.with_suffix('.png')}\nSaved {stem.with_suffix('.pdf')}\n104 points; US 8, China 4, France 1 per pair; Frontier 5, open-weight 8.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=default_input_dir(),
        help="Directory containing model_pair_gaps.csv and median_results.json")
    parser.add_argument("--out-dir", type=Path, help="PNG/PDF output directory (defaults to draft plots)")
    parser.add_argument("--dpi", type=int, default=400, help="PNG resolution; default 400")
    args = parser.parse_args()
    export(args.input_dir, args.out_dir or args.input_dir.resolve().parents[1] / "plots", args.dpi)


if __name__ == "__main__":
    main()
