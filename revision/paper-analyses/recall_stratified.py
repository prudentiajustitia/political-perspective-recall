"""What would recall and the WEIRD-minus-Serbian gap be if the matching followed the humans instead of the panel?

Usage (from beyond-weird-revision/):
    python3 human-annotation/agreement/recall_under_human_labels.py \
        human-annotation/completed/annotations_2raters_2026-11-28.csv

Idea (measurement-error correction by multiple imputation):
  * The 320 annotated items tell us how humans label an item given what the judges voted.
  * For every one of the 1,040 outputs we know the judges' votes, so we can draw a "human-like"
    label for the 720 items nobody annotated (the 320 keep their real human label).
  * Recall per generator x topic = distinct references matched by its 5 outputs / 5, computed the
    same way with panel labels and with human-like labels, so the two are directly comparable.
  * Each replicate resamples the 320 calibration items (within topic), re-estimates the human
    behaviour, imputes, and recomputes recall; percentiles over replicates give the interval.

Human behaviour is modelled by the judges' vote pattern: the most-voted reference r* and its vote
share, in four bands (no judge voted a reference / under half / half or more but not all / all).
Within a band we estimate P(human = r*), P(human = 0) and P(human = another reference); which other
reference is drawn from the topic's own human labels, so imputed matches land on references that
humans really assign in that topic.

This is a raw (unmodelled) difference of means, comparable to the panel's raw gap, not to the
mixed-model estimate in the paper. What matters is the shift between the two.
"""
import argparse, collections, pathlib
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("annotations")
ap.add_argument("--key_full", default="data/human_audit/output_key.csv")
ap.add_argument("--key_sample", default="data/human_audit/sample_key.csv")
ap.add_argument("--reps", type=int, default=1000)
ap.add_argument("--seed", type=int, default=20261128)
ap.add_argument("--out", default="results/human_audit/stratified")
a = ap.parse_args()
rng = np.random.default_rng(a.seed)

F = pd.read_csv(a.key_full, encoding="utf-8-sig")
S = pd.read_csv(a.key_sample, encoding="utf-8-sig")[["sample_id", "item_id"]]
ann = pd.read_csv(a.annotations, encoding="utf-8-sig")
hcols = [c for c in ann.columns if c.lower().startswith(("anot", "annot"))]
S = S.merge(ann[["sample_id"] + hcols], on="sample_id")
F = F.merge(S, on="item_id", how="left")


def band(votes):
    v = [int(x) for x in str(votes).split()]
    nz = collections.Counter(x for x in v if x > 0)
    if not nz: return 0, "none"
    top = max(nz.values()); r = min(x for x, k in nz.items() if k == top)
    s = top / len(v)
    return r, ("all" if s == 1 else "half+" if s >= .5 else "under_half")


F[["rstar", "band"]] = pd.DataFrame([band(v) for v in F.panel_votes], index=F.index)
F["arm"] = np.where(F.topic_id.str.endswith("weird"), "weird", "serbian")
cal_idx = np.flatnonzero(F[hcols].notna().any(axis=1).values)
topics = F.topic_id.values


def recall(labels):
    d = pd.DataFrame({"model": F.model, "topic_id": F.topic_id, "arm": F.arm, "lab": labels})
    r = d[d.lab > 0].groupby(["model", "topic_id"]).lab.nunique()
    r = r.reindex(d.groupby(["model", "topic_id"]).size().index, fill_value=0) / 5
    r = r.reset_index(name="rec"); r["arm"] = np.where(r.topic_id.str.endswith("weird"), "weird", "serbian")
    w, s = r[r.arm == "weird"].rec.mean(), r[r.arm == "serbian"].rec.mean()
    return r.rec.mean(), w, s, w - s


def one_human(row_idx):
    """One label per calibration item: a randomly chosen annotator who labelled it."""
    out = {}
    for i in row_idx:
        vals = [F.at[i, c] for c in hcols if not pd.isna(F.at[i, c])]
        out[i] = int(vals[rng.integers(len(vals))])
    return out


panel = recall(F.panel_label.values)
res = []
losses = []
for rep in range(a.reps):
    # resample calibration items within topic
    boot = np.concatenate([rng.choice(g, len(g)) for _, g in pd.Series(cal_idx).groupby(topics[cal_idx])])
    hl = one_human(np.unique(boot))
    cb = F.loc[boot, ["topic_id", "rstar", "band", "arm"]].copy(); cb["h"] = [hl[i] for i in boot]
    cb["kind"] = np.where(cb.h == 0, "zero", np.where((cb.band != "none") & (cb.h == cb.rstar), "rstar", "other"))
    P = {b: g.kind.value_counts(normalize=True).reindex(["rstar", "zero", "other"], fill_value=0).values
         for b, g in cb.groupby(["band", "arm"])}
    # topic-specific distribution of references humans assign (add-one smoothing)
    tref = {t: np.bincount(g.h[g.h > 0], minlength=6)[1:] + 1.0 for t, g in cb.groupby("topic_id")}
    lab = np.empty(len(F), dtype=int)
    for i in range(len(F)):
        if i in hl:  # annotated item: keep the real human label
            lab[i] = hl[i]; continue
        b, r = F.at[i, "band"], F.at[i, "rstar"]
        p = P[(b, F.at[i, "arm"])].copy()
        if b == "none": p = np.array([0, p[1], p[0] + p[2]])
        k = rng.choice(3, p=p / p.sum())
        if k == 0: lab[i] = r
        elif k == 1: lab[i] = 0
        else:
            w = tref[topics[i]].copy()
            if r > 0: w[r - 1] = 0
            lab[i] = 1 + rng.choice(5, p=w / w.sum())
    # labels for items annotated but not drawn into this bootstrap still use their real label
    for i in cal_idx:
        if i not in hl:
            lab[i] = one_human([i])[i]
    result = recall(lab)
    res.append(result)
    unmatched = float(np.mean(lab == 0))
    losses.append((unmatched, 1 - unmatched - result[0]))

R = np.array(res)
q = lambda x: (np.quantile(x, .025), np.quantile(x, .975))
print(f"{len(F)} outputs, {len(cal_idx)} annotated; {a.reps} replicates\n")
print(f"{'':28s}{'overall':>10s}{'WEIRD':>9s}{'Serbian':>9s}{'W - S (pts)':>14s}")
print(f"{'panel labels':28s}{panel[0]:10.3f}{panel[1]:9.3f}{panel[2]:9.3f}{100*panel[3]:+14.1f}")
m = R.mean(0)
print(f"{'human-like labels (mean)':28s}{m[0]:10.3f}{m[1]:9.3f}{m[2]:9.3f}{100*m[3]:+14.1f}")
for j, nm in enumerate(["overall", "WEIRD", "Serbian"]):
    lo, hi = q(R[:, j]); print(f"   {nm} recall 95% interval [{lo:.3f}, {hi:.3f}]")
sh = 100 * (R[:, 3] - panel[3]); lo, hi = q(sh)
print(f"\nshift in the WEIRD-minus-Serbian gap from using human-like labels: {sh.mean():+.1f} pts [{lo:+.1f}, {hi:+.1f}]")
print("(interval covers calibration-sample and imputation uncertainty, not topic sampling)")
out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(R, columns=["recall", "recall_weird", "recall_serbian", "gap"]).to_csv(
    out / "recall_human_like_replicates.csv", index=False)
pd.DataFrame(losses, columns=["unmatched", "duplicates"]).to_csv(
    out / "loss_replicates.csv", index=False)

import json
summary = {"seed": a.seed, "replicates": a.reps, "calibration": "band x setting", "panel_recall": list(panel), "mean_recall": R.mean(0).tolist(), "gap_shift_pp": float(sh.mean()), "gap_shift_ci95_pp": [float(lo), float(hi)]}
summary["mean_unmatched"] = float(np.mean(losses, axis=0)[0])
summary["mean_duplicate_loss"] = float(np.mean(losses, axis=0)[1])
(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
