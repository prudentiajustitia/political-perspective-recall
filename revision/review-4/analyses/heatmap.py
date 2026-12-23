"""Reviewer 2: reference-by-generator recovery heatmap (appendix figure). Run from beyond-weird-revision/."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
jr = pd.read_csv("outputs/judge_ref.csv"); cells = pd.read_csv("outputs/cells.csv")
names = cells.drop_duplicates("generator").set_index("generator").display_name
M = jr.groupby(["generator", "ref_id"]).recovered.mean().unstack()
M = M.loc[M.mean(axis=1).sort_values(ascending=False).index]
M = M[M.mean(axis=0).sort_values(ascending=False).index]
cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
plt.rcParams.update({"font.family": "serif", "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42})
fig, (ax0, ax) = plt.subplots(2, 1, figsize=(6.3, 2.75), gridspec_kw={"height_ratios": [0.35, 13], "hspace": 0.04})
arm = np.array([1 if "weird" in c else 0 for c in M.columns])[None, :]
ax0.imshow(arm, aspect="auto", cmap=LinearSegmentedColormap.from_list("a", ["#c9611f", "#5b5b5b"]), interpolation="nearest")
ax0.set_xticks([]); ax0.set_yticks([0]); ax0.set_yticklabels(["Setting"])
for s in ax0.spines.values(): s.set_visible(False)
im = ax.imshow(M.values, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
ax.set_yticks(range(len(M))); ax.set_yticklabels([names[g].replace(" Preview","") for g in M.index])
ax.set_xticks([0, 19, 39, 59, 79]); ax.set_xticklabels(["1", "20", "40", "60", "80"])
ax.set_xlabel("Reference perspectives, sorted by mean recovery (left: most recovered)")
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=[ax0, ax], fraction=0.025, pad=0.01); cb.set_label("Share of judges"); cb.outline.set_visible(False)

fig.savefig("review-4/figures/heatmap_refs.pdf", bbox_inches="tight"); fig.savefig("review-4/figures/heatmap_refs.png", dpi=200, bbox_inches="tight")
print(M.shape, round(M.values.mean(), 3))
