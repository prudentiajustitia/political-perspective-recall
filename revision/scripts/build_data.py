"""Build analysis tables for the revision analyses from the committed pipeline outputs."""
import json, sys, pandas as pd, numpy as np
R = sys.argv[1]; OUT = sys.argv[2]
meta = {  # category, developer country (paper Table 11 / Sec 3.2, App B.6)
 "anthropic/claude-opus-4.8": ("Frontier","USA"), "openai/gpt-5.5": ("Frontier","USA"),
 "google/gemini-3.1-pro-preview": ("Frontier","USA"), "x-ai/grok-4.3": ("Frontier","USA"),
 "qwen/qwen3.7-max": ("Frontier","China"), "deepseek/deepseek-v4-pro": ("Larger open-weight","China"),
 "moonshotai/kimi-k2.6": ("Larger open-weight","China"), "z-ai/glm-5.2": ("Larger open-weight","China"),
 "meta-llama/llama-4-maverick": ("Larger open-weight","USA"), "mistralai/mistral-large-2512": ("Larger open-weight","France"),
 "openai/gpt-oss-120b": ("Larger open-weight","USA"), "google/gemma-4-31b-it": ("Smaller open-weight","USA"),
 "meta-llama/llama-3.3-70b-instruct": ("Smaller open-weight","USA")}
models = pd.DataFrame(json.load(open(f"{R}/config/models.json")))
models["category"] = models.slug.map(lambda s: meta[s][0]); models["country"] = models.slug.map(lambda s: meta[s][1])
gold = json.load(open(f"{R}/data/gold_standard.json"))["topics"]
refs = pd.DataFrame([dict(topic_id=t["topic_id"], pair=t["pair_id"], arm=t["arm"], topic_title=t["topic_title"],
                          ref_id=p["perspective_id"], tier=p["extremity_tier"], summary=p["summary"])
                     for t in gold for p in t["perspectives"]])
v = pd.read_json(f"{R}/results/adapted/verdicts.jsonl", lines=True)
v = v[v.status == "ok"].drop_duplicates(["generator","topic_id","generation_id","judge"], keep="last")
assert len(v) == 5184, len(v)
# judge x cell x reference: recovered = judge matched ANY of the cell's outputs to the reference
jc = v.groupby(["generator","topic_id","judge"]).size().rename("n_valid").reset_index()
jr = jc.merge(refs[["topic_id","ref_id"]], on="topic_id")
hit = v.dropna(subset=["match"]).groupby(["generator","topic_id","judge"]).match.apply(set).rename("hits").reset_index()
jr = jr.merge(hit, how="left", on=["generator","topic_id","judge"])
jr["recovered"] = [int(isinstance(h,set) and r in h) for h,r in zip(jr.hits, jr.ref_id)]
jr = jr.drop(columns="hits").merge(refs[["ref_id","pair","arm","tier"]], on="ref_id")
fam = json.load(open(f"{R}/results/adapted/panels.json"))["families"]
jr["family"] = jr.generator.map(fam)
jr = jr.merge(models[["slug","category","country"]].rename(columns={"slug":"generator"}), on="generator")
jr["setting"] = np.where(jr.arm=="weird", 0.5, -0.5)
jr.to_csv(f"{OUT}/judge_ref.csv", index=False)
# cells: model x topic recall (pipeline authoritative gold_credit)
gc = pd.read_csv(f"{R}/results/agg/gold_credit.csv")
cells = gc.groupby(["generator","topic_id"]).credit_sum.mean().rename("recall").reset_index()
cells = cells.merge(refs.drop_duplicates("topic_id")[["topic_id","pair","arm"]], on="topic_id")
cells["family"] = cells.generator.map(fam)
cells = cells.merge(models[["slug","display_name","category","country"]].rename(columns={"slug":"generator"}), on="generator")
cells["setting"] = np.where(cells.arm=="weird", 0.5, -0.5)
cells.to_csv(f"{OUT}/cells.csv", index=False)
# check: judge-level recovery averaged over judges vs recall
chk = jr.groupby(["generator","topic_id","judge"]).recovered.mean().groupby(["generator","topic_id"]).mean().rename("jr_recall").reset_index().merge(cells, on=["generator","topic_id"])
print("cells", len(cells), "jr rows", len(jr), "max |jr_recall-recall|", (chk.jr_recall-chk.recall).abs().max(),
      "n cells differing >1e-9:", ((chk.jr_recall-chk.recall).abs()>1e-9).sum())
# per-reference credit
gc = gc.merge(refs.rename(columns={"ref_id":"gold_id"}), on=["topic_id","gold_id"])
gc.to_csv(f"{OUT}/gold_credit_annot.csv", index=False)
refs.to_csv(f"{OUT}/refs.csv", index=False)
print(cells.groupby("arm").recall.agg(["mean","median"]))
