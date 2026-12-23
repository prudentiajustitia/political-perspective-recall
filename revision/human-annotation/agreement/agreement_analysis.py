"""Human annotators vs. the LLM judge panel on the 320-item sample.

Usage (from beyond-weird-revision/):
    python3 human-annotation/agreement/agreement_analysis.py \
        human-annotation/completed/annotations_2raters_2026-11-28.csv

Optional flags (defaults shown):
    --key    data/human_audit/sample_key.csv
    --votes  data/human_audit/judge_votes_sample.csv
    --boot 2000  --seed 20261128  --out results/human_audit

Input: one CSV with a `sample_id` column and one column per annotator whose
name starts with "anot"/"annot" (labels 0-5, blank = not labelled). More
annotators are picked up automatically.

What it computes (all with 95% bootstrap CIs that resample whole topic pairs,
because items within a controversy are not independent):
  1. human-human agreement
  2. each human, and the human consensus, vs. the panel's plurality verdict
  3. each human vs. each individual judge, plus each judge vs. the other judges
  4. everything split by setting (WEIRD vs Serbian) and WEIRD-minus-Serbian
     differences, including the difference-in-differences of match rates
  5. the pre-registered outcome (A / B / C) from framing/human_judge_framing.md

Statistics: raw agreement, Cohen's kappa, kappa_topic (chance agreement computed
within topic, since "3" means a different reference in every topic),
Krippendorff's alpha (nominal; handles missing labels and >2 raters),
Gwet's AC1 (robust to prevalence skew), and the same on the binary
match / no-match collapse. Needs only numpy and pandas.
"""
import argparse, collections, json, pathlib
import numpy as np, pandas as pd

NEVER = {("pair02_serbian", 5), ("pair02_weird", 5), ("pair05_weird", 3),
         ("pair06_serbian", 3), ("pair07_weird", 4)}  # never recovered by any judge (judge_ref.csv)
SHORT = {"anthropic/claude-sonnet-5": "Claude Sonnet 5", "deepseek/deepseek-v4-pro": "DeepSeek V4 Pro",
         "google/gemini-3.1-pro-preview": "Gemini 3.1 Pro", "moonshotai/kimi-k2.6": "Kimi K2.6",
         "openai/gpt-5.5": "GPT-5.5", "x-ai/grok-4.5": "Grok 4.5", "qwen/qwen3.7-max": "Qwen3.7 Max"}


# ----------------------------------------------------------------------------- statistics
def _pe_cohen(a, b, cats):
    return sum((a == c).mean() * (b == c).mean() for c in cats)


def _pe_gwet(a, b, cats):
    q = len(cats)
    if q < 2: return np.nan
    pi = [((a == c).mean() + (b == c).mean()) / 2 for c in cats]
    return sum(p * (1 - p) for p in pi) / (q - 1)


def pair_stats(a, b, topic, n_cats=6):
    """Agreement between two label vectors (numpy int arrays, no missing)."""
    n = len(a)
    if n == 0: return {}
    po = (a == b).mean()
    cats = np.unique(np.r_[a, b])
    pe = _pe_cohen(a, b, cats)
    # kappa_topic: chance agreement within topic, weighted by topic size
    pet = 0.0
    for t in np.unique(topic):
        m = topic == t
        pet += m.mean() * _pe_cohen(a[m], b[m], np.unique(np.r_[a[m], b[m]]))
    # Gwet AC1 over the full label set 0..5 (q = 6)
    pi = [((a == c).mean() + (b == c).mean()) / 2 for c in range(n_cats)]
    pe_g = sum(p * (1 - p) for p in pi) / (n_cats - 1)
    ab, bb = a > 0, b > 0
    pob = (ab == bb).mean()
    peb = _pe_cohen(ab, bb, [True, False]); pgb = _pe_gwet(ab, bb, [True, False])
    return dict(n=n, exact=po, kappa=_k(po, pe), kappa_topic=_k(po, pet), ac1=_k(po, pe_g),
                alpha=kalpha(np.c_[a, b].astype(float)),
                binary=pob, kappa_bin=_k(pob, peb), ac1_bin=_k(pob, pgb),
                match_a=ab.mean(), match_b=bb.mean(),
                a_match_b_no=(ab & ~bb).mean(), a_no_b_match=(~ab & bb).mean(),
                same_ref_if_both_match=(a[ab & bb] == b[ab & bb]).mean() if (ab & bb).any() else np.nan)


def _k(po, pe):
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def kalpha(M):
    """Krippendorff's alpha, nominal. M: items x raters, NaN = missing (vectorised coincidence matrix)."""
    M = np.asarray(M, dtype=float)
    vals = np.unique(M[~np.isnan(M)])
    if len(vals) < 2: return np.nan
    C = np.stack([(M == v).sum(1) for v in vals], 1).astype(float)   # items x categories
    m = C.sum(1); keep = m >= 2
    C, m = C[keep], m[keep]
    w = 1.0 / (m - 1)
    o = (C * w[:, None]).T @ C - np.diag((C * w[:, None]).sum(0))
    nc = o.sum(1); n = nc.sum()
    do = n - np.trace(o)
    de = (n * n - (nc ** 2).sum()) / (n - 1)
    return 1 - do / de if de > 0 else np.nan


def plurality(v):
    """Panel rule from build_annotation_csv.py: plurality, ties -> 0 if 0 is tied, else lowest id."""
    c = collections.Counter(v); top = max(c.values())
    tied = sorted(x for x, k in c.items() if k == top)
    return 0 if 0 in tied else tied[0]


# ----------------------------------------------------------------------------- bootstrap
class Boot:
    """Cluster bootstrap over topic pairs (each draw keeps both settings of a pair)."""
    def __init__(self, D, B, seed):
        self.pairs = D.pair.unique()
        self.rows = {p: np.flatnonzero(D.pair.values == p) for p in self.pairs}
        rng = np.random.default_rng(seed)
        self.draws = [np.concatenate([self.rows[p] for p in rng.choice(self.pairs, len(self.pairs))])
                      for _ in range(B)]

    def ci(self, fn):
        vals = np.array([fn(ix) for ix in self.draws], dtype=float)
        return np.nanquantile(vals, .025), np.nanquantile(vals, .975)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("annotations")
    ap.add_argument("--key", default="data/human_audit/sample_key.csv")
    ap.add_argument("--votes", default="data/human_audit/judge_votes_sample.csv")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--out", default="results/human_audit")
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)

    key = pd.read_csv(a.key, encoding="utf-8-sig")
    key["pair"] = key.topic_id.str.slice(0, 6)
    ann = pd.read_csv(a.annotations, encoding="utf-8-sig")
    hcols = [c for c in ann.columns if c.lower().startswith(("anot", "annot"))]
    H = [f"H{i+1}" for i in range(len(hcols))]
    ann = ann[["sample_id"] + hcols].rename(columns=dict(zip(hcols, H)))
    for h in H:
        ann[h] = pd.to_numeric(ann[h], errors="coerce")
        bad = ann[h].notna() & ~ann[h].isin(range(6))
        if bad.any(): print(f"WARNING {h}: {bad.sum()} labels outside 0-5 set to missing"); ann.loc[bad, h] = np.nan
    V = pd.read_csv(a.votes)
    judges = sorted(V.judge.unique(), key=lambda j: -(V.judge == j).sum())
    JW = V.pivot(index="sample_id", columns="judge", values="vote")
    D = key.merge(ann, on="sample_id", how="left").merge(JW, left_on="sample_id", right_index=True, how="left")
    # recompute the panel verdict from the individual votes and check it against the key
    D["panel"] = [plurality([int(r[j]) for j in judges if not pd.isna(r[j])]) for _, r in D.iterrows()]
    assert (D.panel == D.panel_label).all(), "panel verdict does not reproduce from judge votes"
    both = D[H].notna().all(axis=1)
    D["consensus"] = np.where(both & (D[H].nunique(axis=1) == 1), D[H[0]], np.nan)
    boot = Boot(D, a.boot, a.seed)

    print(f"{len(D)} items, {len(H)} annotators, {len(judges)} judges")
    for h, c in zip(H, hcols):
        miss = D[D[h].isna()]
        print(f"  {h} = column '{c}': {D[h].notna().sum()} labelled"
              + (f"; missing {len(miss)} ({', '.join(f'{t}: {n}' for t, n in miss.topic_id.value_counts().items())})" if len(miss) else ""))
    print(f"  items labelled by all annotators: {both.sum()}; humans agree exactly on {D.consensus.notna().sum()}")
    print("  no 'unsure' column in this file, so the 'excluding unsure' sensitivity is not available\n")

    rows = []  # long results table

    def compare(name, x, y, scope="all", subset=None, ci=True):
        """Agreement of column x with column y on items where both are present (subset = boolean mask)."""
        m = D[x].notna() & D[y].notna()
        if subset is not None: m &= subset
        m = m.values
        tp = D.topic_id.values
        xa, ya = D[x].values, D[y].values

        def f(ix):
            ix = ix[m[ix]]
            return pair_stats(xa[ix].astype(int), ya[ix].astype(int), tp[ix])
        s = f(np.arange(len(D)))
        draws = [f(ix) for ix in boot.draws] if ci else []
        for k, v in s.items():
            r = dict(comparison=name, a=x, b=y, scope=scope, metric=k, value=v, lo=np.nan, hi=np.nan)
            if ci and k in ("exact", "kappa", "kappa_topic", "ac1", "alpha", "binary", "kappa_bin", "ac1_bin"):
                vals = np.array([d_.get(k, np.nan) for d_ in draws], dtype=float)
                r["lo"], r["hi"] = np.nanquantile(vals, .025), np.nanquantile(vals, .975)
            rows.append(r)
        return s

    arms = {"WEIRD": (D.arm == "weird").values, "Serbian": (D.arm != "weird").values}

    # ---- 1. human-human
    print("=" * 100 + "\n1. HUMAN-HUMAN AGREEMENT\n")
    hh = {}
    for i in range(len(H)):
        for j in range(i + 1, len(H)):
            for sc, sub in [("all", None)] + list(arms.items()):
                hh[(H[i], H[j], sc)] = compare(f"{H[i]} vs {H[j]}", H[i], H[j], sc, None if sub is None else sub)
    if len(H) > 1:
        Mh = D[H].values.astype(float)
        a_h = kalpha(Mh); a_h_ci = boot.ci(lambda ix: kalpha(Mh[ix]))
        print(f"  Krippendorff alpha, all {len(H)} annotators (missing allowed): {a_h:.3f} [{a_h_ci[0]:.3f}, {a_h_ci[1]:.3f}]")
        rows.append(dict(comparison="alpha humans", scope="all", metric="alpha", value=a_h, lo=a_h_ci[0], hi=a_h_ci[1]))
    Mj = D[judges].values.astype(float)
    a_j = kalpha(Mj); a_j_ci = boot.ci(lambda ix: kalpha(Mj[ix]))
    Mall = D[H + judges].values.astype(float)
    a_all = kalpha(Mall); a_all_ci = boot.ci(lambda ix: kalpha(Mall[ix]))
    print(f"  Krippendorff alpha, all judges: {a_j:.3f} [{a_j_ci[0]:.3f}, {a_j_ci[1]:.3f}]")
    print(f"  Krippendorff alpha, humans + judges together: {a_all:.3f} [{a_all_ci[0]:.3f}, {a_all_ci[1]:.3f}]")
    rows += [dict(comparison="alpha judges", scope="all", metric="alpha", value=a_j, lo=a_j_ci[0], hi=a_j_ci[1]),
             dict(comparison="alpha humans+judges", scope="all", metric="alpha", value=a_all, lo=a_all_ci[0], hi=a_all_ci[1])]
    hdr = f"  {'pair':14s}{'scope':9s}{'n':>5s}{'exact':>8s}{'kappa':>8s}{'k_topic':>9s}{'AC1':>7s}{'alpha':>7s}{'binary':>8s}{'k_bin':>7s}{'AC1bin':>8s}"
    print(hdr)
    for (x, y, sc), s in hh.items():
        print(f"  {x+'-'+y:14s}{sc:9s}{s['n']:5d}{s['exact']:8.3f}{s['kappa']:8.3f}{s['kappa_topic']:9.3f}{s['ac1']:7.3f}"
              f"{s['alpha']:7.3f}{s['binary']:8.3f}{s['kappa_bin']:7.3f}{s['ac1_bin']:8.3f}")
    print("  human match rates (any reference):", ", ".join(f"{h} {(D[h].dropna() > 0).mean():.3f} (n={D[h].notna().sum()})" for h in H))

    # ---- 2. humans vs panel
    print("\n" + "=" * 100 + "\n2. HUMANS vs PANEL PLURALITY VERDICT\n")
    print(hdr.replace("pair", "rater"))
    hp = {}
    for x in H + ["consensus"]:
        for sc, sub in [("all", None)] + list(arms.items()):
            s = compare(f"{x} vs panel", x, "panel", sc, sub); hp[(x, sc)] = s
            print(f"  {x:14s}{sc:9s}{s['n']:5d}{s['exact']:8.3f}{s['kappa']:8.3f}{s['kappa_topic']:9.3f}{s['ac1']:7.3f}"
                  f"{s['alpha']:7.3f}{s['binary']:8.3f}{s['kappa_bin']:7.3f}{s['ac1_bin']:8.3f}")
    print("  (consensus = items where all annotators gave the same label; these are easier items, so it is an upper bound)")

    # pooled long format = what the pre-registered thresholds were written for
    L = pd.concat([D.assign(human=D[h], annotator=h) for h in H])
    L = L[L.human.notna()].reset_index(drop=True)
    L["human"] = L.human.astype(int)
    Lb = Boot(L, a.boot, a.seed)
    lp = pair_stats(L.human.values, L.panel.values, L.topic_id.values)
    print(f"\n  POOLED (all human labels stacked, n={lp['n']}): exact {lp['exact']:.3f}  kappa_topic {lp['kappa_topic']:.3f}  "
          f"binary {lp['binary']:.3f}  AC1 {lp['ac1']:.3f}")
    pdraws = [pair_stats(L.human.values[ix], L.panel.values[ix], L.topic_id.values[ix]) for ix in Lb.draws]
    for k in ("exact", "kappa_topic", "binary", "ac1", "alpha", "kappa", "match_a", "match_b"):
        vals = np.array([d_[k] for d_ in pdraws]); lo, hi = np.quantile(vals, .025), np.quantile(vals, .975)
        rows.append(dict(comparison="pooled humans vs panel", scope="all", metric=k, value=lp[k], lo=lo, hi=hi))
        print(f"     {k:12s} {lp[k]:.3f} [{lo:.3f}, {hi:.3f}]")
    print(f"  match rate humans {lp['match_a']:.3f} vs panel {lp['match_b']:.3f};  human-match/panel-no {lp['a_match_b_no']:.3f}, "
          f"human-no/panel-match {lp['a_no_b_match']:.3f}; same reference when both match {lp['same_ref_if_both_match']:.3f}")

    # alternative-annotator test: is the panel as close to each human as the other human is?
    print("\n  Panel as a substitute annotator (agreement with Hi: panel minus other human; same items):")
    alt = {}
    if len(H) > 1:
        for h in H:
            others = [o for o in H if o != h]
            m = (D[H].notna().all(axis=1)).values
            tp = D.topic_id.values
            def delta(ix, h=h, met="kappa_topic"):
                ix = ix[m[ix]]
                y = D[h].values[ix].astype(int)
                sp = pair_stats(D.panel.values[ix].astype(int), y, tp[ix])[met]
                so = np.mean([pair_stats(D[o].values[ix].astype(int), y, tp[ix])[met] for o in others])
                return sp - so
            for met in ("kappa_topic", "exact", "binary"):
                pt = delta(np.arange(len(D)), met=met); lo, hi = boot.ci(lambda ix: delta(ix, met=met))
                alt[(h, met)] = (pt, lo, hi)
                rows.append(dict(comparison=f"panel minus other human, agreement with {h}", scope="all", metric=met, value=pt, lo=lo, hi=hi))
                print(f"    {h} {met:12s} {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    # ---- 3. per judge
    print("\n" + "=" * 100 + "\n3. EACH JUDGE: vs each human, vs human consensus, vs the other judges\n")
    jrows = []
    for j in judges:
        others = [o for o in judges if o != j]
        D["_others"] = [plurality([int(r[o]) for o in others if not pd.isna(r[o])]) if not pd.isna(r[j]) else np.nan
                        for _, r in D.iterrows()]
        rec = dict(judge=SHORT.get(j, j), n_items=int(D[j].notna().sum()), match_rate=(D[j] > 0)[D[j].notna()].mean())
        for x in H + ["consensus", "_others"]:
            lab = "others" if x == "_others" else x
            s = compare(f"{SHORT.get(j, j)} vs {lab}", j, x, "all", ci=(x != "_others"))
            rec[f"{lab}_n"] = s["n"]; rec[f"{lab}_exact"] = s["exact"]; rec[f"{lab}_ktopic"] = s["kappa_topic"]
            rec[f"{lab}_binary"] = s["binary"]
        # pooled humans vs this judge, plus setting split and did
        Lj = L[L[j].notna()]
        ps = pair_stats(Lj.human.values, Lj[j].values.astype(int), Lj.topic_id.values)
        rec["humans_pooled_ktopic"] = ps["kappa_topic"]; rec["humans_pooled_exact"] = ps["exact"]
        for arm, nm in (("weird", "W"), ("serbian", "S")):
            g = Lj[Lj.arm == arm]
            sa = pair_stats(g.human.values, g[j].values.astype(int), g.topic_id.values)
            rec[f"{nm}_exact"] = sa["exact"]; rec[f"{nm}_ktopic"] = sa["kappa_topic"]
            rec[f"{nm}_gap"] = sa["match_a"] - sa["match_b"]  # human minus judge match rate
        rec["did_match_rate"] = rec["W_gap"] - rec["S_gap"]
        if len(Lj.pair.unique()) >= 4 and len(Lj) > 100:
            bj = Boot(Lj.reset_index(drop=True), a.boot, a.seed)
            Ljr = Lj.reset_index(drop=True)
            def didf(ix, Ljr=Ljr, j=j):
                g = Ljr.iloc[ix]; w = g[g.arm == "weird"]; s_ = g[g.arm != "weird"]
                if len(w) == 0 or len(s_) == 0: return np.nan
                return ((w.human > 0).mean() - (w[j] > 0).mean()) - ((s_.human > 0).mean() - (s_[j] > 0).mean())
            rec["did_lo"], rec["did_hi"] = bj.ci(didf)
        jrows.append(rec)
    D.drop(columns="_others", inplace=True)
    J = pd.DataFrame(jrows)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
    show = ["judge", "n_items", "match_rate"] + [f"{h}_ktopic" for h in H] + ["consensus_ktopic", "others_ktopic",
            "humans_pooled_exact", "W_ktopic", "S_ktopic", "did_match_rate", "did_lo", "did_hi"]
    print(J[[c for c in show if c in J]].round(3).to_string(index=False))
    print("  others = the same judge vs. the plurality of the other judges on the same items (judge-judge benchmark)")
    print("  did_match_rate = (human - judge match rate) in WEIRD minus the same in Serbian; 0 = same error in both settings")
    J.to_csv(out / "per_judge.csv", index=False)

    # ---- 4. setting differences (pre-registered, pooled human labels vs panel)
    print("\n" + "=" * 100 + "\n4. WEIRD minus SERBIAN (pooled human labels vs panel; CI resamples topic pairs)\n")
    def armdiff(ix, d=L):
        g = d.iloc[ix]; w = g[g.arm == "weird"]; s_ = g[g.arm != "weird"]
        if len(w) == 0 or len(s_) == 0: return {}
        sw = pair_stats(w.human.values, w.panel.values, w.topic_id.values)
        ss = pair_stats(s_.human.values, s_.panel.values, s_.topic_id.values)
        r = {k: sw[k] - ss[k] for k in ("exact", "kappa_topic", "binary", "ac1", "match_a", "match_b")}
        r["did_match_rate"] = (sw["match_a"] - sw["match_b"]) - (ss["match_a"] - ss["match_b"])
        return r
    diffs = {}
    for scope, d in [("all labels", L), ("items labelled by every annotator", L[L.sample_id.isin(D.sample_id[both])].reset_index(drop=True))]:
        bb = Lb if scope == "all labels" else Boot(d, a.boot, a.seed)
        pt = armdiff(np.arange(len(d)), d)
        adraws = [armdiff(ix, d) for ix in bb.draws]
        print(f"  [{scope}] n={len(d)}")
        for k, v in pt.items():
            vals = np.array([x_.get(k, np.nan) for x_ in adraws], dtype=float)
            lo, hi = np.nanquantile(vals, .025), np.nanquantile(vals, .975)
            diffs[(scope, k)] = (v, lo, hi)
            rows.append(dict(comparison="WEIRD minus Serbian, pooled humans vs panel", scope=scope, metric=k, value=v, lo=lo, hi=hi))
            print(f"     {k:16s} {v:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        for arm in ("weird", "serbian"):
            g = d[d.arm == arm]
            s = pair_stats(g.human.values, g.panel.values, g.topic_id.values)
            print(f"     {arm:8s} n={s['n']} exact {s['exact']:.3f} kappa_topic {s['kappa_topic']:.3f} binary {s['binary']:.3f} "
                  f"human match {s['match_a']:.3f} panel match {s['match_b']:.3f}")
    # small-cluster check: one DiD per topic pair, t-interval over the 8 pairs (no bootstrap)
    from math import sqrt
    pdid = []
    for p_, g in L.groupby("pair"):
        w = g[g.arm == "weird"]; s_ = g[g.arm != "weird"]
        pdid.append(((w.human > 0).mean() - (w.panel > 0).mean()) - ((s_.human > 0).mean() - (s_.panel > 0).mean()))
    pdid = np.array(pdid); tcrit = {7: 2.365, 6: 2.447, 5: 2.571}.get(len(pdid) - 1, 2.0)
    se = pdid.std(ddof=1) / sqrt(len(pdid))
    print(f"  did_match_rate, one value per topic pair (t-interval, {len(pdid)} pairs): {pdid.mean():+.3f} "
          f"[{pdid.mean() - tcrit * se:+.3f}, {pdid.mean() + tcrit * se:+.3f}]; per pair: {np.round(pdid, 3).tolist()}")
    rows.append(dict(comparison="WEIRD minus Serbian, did per pair t-interval", scope="all labels", metric="did_match_rate",
                     value=pdid.mean(), lo=pdid.mean() - tcrit * se, hi=pdid.mean() + tcrit * se))
    print("  Kind of disagreement by setting (share of all labels):")
    for arm, g in L.groupby("arm"):
        hm, pm = g.human > 0, g.panel > 0
        print(f"     {arm:8s} human match/panel none {(hm & ~pm).mean():.3f}   human none/panel match {(~hm & pm).mean():.3f}   "
              f"both match, different reference {(hm & pm & (g.human != g.panel)).mean():.3f}   agree {(g.human == g.panel).mean():.3f}")
    # human-human by setting difference
    if len(H) > 1:
        def hhdiff(ix, met):
            w = arms["WEIRD"][ix]; mm = both.values[ix]; tp = D.topic_id.values[ix]
            A0, A1 = D[H[0]].values[ix], D[H[1]].values[ix]
            sw = pair_stats(A0[w & mm].astype(int), A1[w & mm].astype(int), tp[w & mm])
            ss = pair_stats(A0[~w & mm].astype(int), A1[~w & mm].astype(int), tp[~w & mm])
            return sw.get(met, np.nan) - ss.get(met, np.nan)
        for met in ("kappa_topic", "binary"):
            pt = hhdiff(np.arange(len(D)), met); lo, hi = boot.ci(lambda ix: hhdiff(ix, met))
            print(f"  human-human {met} WEIRD minus Serbian: {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            rows.append(dict(comparison="WEIRD minus Serbian, H1 vs H2", scope="all", metric=met, value=pt, lo=lo, hi=hi))

    # ---- 5. agreement level, never-recovered, per topic
    print("\n" + "=" * 100 + "\n5. DIAGNOSTICS\n")
    print("  By panel agreement level (pooled humans vs panel):")
    for lvl, g in L.groupby("agreement_level"):
        s = pair_stats(g.human.values, g.panel.values, g.topic_id.values)
        print(f"     {lvl:18s} n={s['n']:4d} exact {s['exact']:.3f} binary {s['binary']:.3f}")
    nv = L[[(t, h) in NEVER for t, h in zip(L.topic_id, L.human)]]
    on = L[L.topic_id.isin({t for t, _ in NEVER})]
    print(f"  Never-recovered references: humans assigned one in {len(nv)} of {len(on)} labels on those five topics"
          f" ({nv.annotator.value_counts().to_dict()}); panel label on those: {nv.panel.value_counts().to_dict()}")
    if len(nv): nv[["sample_id", "annotator", "topic_id", "human", "panel", "panel_votes"]].to_csv(out / "never_recovered_hits.csv", index=False)
    print("  Per topic (pooled humans vs panel; human-human):")
    trows = []
    for t, g in L.groupby("topic_id"):
        s = pair_stats(g.human.values, g.panel.values, g.topic_id.values)
        gd = D[(D.topic_id == t) & both]
        shh = pair_stats(gd[H[0]].values.astype(int), gd[H[1]].values.astype(int), gd.topic_id.values) if len(H) > 1 and len(gd) else {}
        trows.append(dict(topic_id=t, n=s["n"], hp_exact=s["exact"], hp_ktopic=s["kappa_topic"], human_match=s["match_a"],
                          panel_match=s["match_b"], hh_n=shh.get("n", 0), hh_exact=shh.get("exact", np.nan)))
    T = pd.DataFrame(trows); print(T.round(3).to_string(index=False)); T.to_csv(out / "per_topic.csv", index=False)

    # confusion matrices
    for h in H:
        pd.crosstab(D[h], D.panel, rownames=[h], colnames=["panel"]).to_csv(out / f"confusion_{h}_vs_panel.csv")
    if len(H) > 1:
        pd.crosstab(D[H[0]], D[H[1]]).to_csv(out / "confusion_H1_vs_H2.csv")

    # ---- 6. pre-registered decision (framing/human_judge_framing.md)
    print("\n" + "=" * 100 + "\n6. PRE-REGISTERED OUTCOME (criteria fixed 2026-11-23)\n")
    did = diffs[("all labels", "did_match_rate")]; bdiff = diffs[("all labels", "binary")]
    kt = lp["kappa_topic"]
    hh_kt = np.mean([hh[(H[i], H[j], "all")]["kappa_topic"] for i in range(len(H)) for j in range(i + 1, len(H))]) if len(H) > 1 else np.nan
    C = (did[1] > 0 or did[2] < 0) or abs(bdiff[0]) > 0.05
    A = (kt >= 0.70 or kt >= hh_kt) and not C
    Bc = 0.40 <= kt < 0.70 and not C
    outcome = "C (differential error)" if C else "A (panel validated)" if A else "B (noisy but unbiased)" if Bc else "below B (kappa_topic < 0.40)"
    print(f"  human-panel kappa_topic (pooled) = {kt:.3f};  human-human kappa_topic = {hh_kt:.3f}")
    print(f"  did_match_rate = {did[0]:+.3f} [{did[1]:+.3f}, {did[2]:+.3f}]  -> CI excludes 0: {did[1] > 0 or did[2] < 0}")
    print(f"  binary agreement WEIRD minus Serbian = {bdiff[0]:+.3f}  -> |diff| > 5 pts: {abs(bdiff[0]) > 0.05}")
    print(f"  ==> OUTCOME {outcome}")

    R = pd.DataFrame(rows); R.to_csv(out / "agreement_long.csv", index=False)
    json.dump({"outcome": outcome, "kappa_topic_pooled": kt, "hh_kappa_topic": hh_kt, "did": did, "binary_diff": bdiff},
              open(out / "decision.json", "w"), indent=1, default=float)
    print(f"\nwrote {out}/ (agreement_long.csv, per_judge.csv, per_topic.csv, confusion_*.csv, decision.json)")


if __name__ == "__main__":
    main()
