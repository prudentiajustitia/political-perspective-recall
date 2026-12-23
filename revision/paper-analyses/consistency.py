# python3 consistency.py revision/outputs/judge_ref.csv
import sys, numpy as np, pandas as pd
d = pd.read_csv(sys.argv[1])
W = d.groupby(['ref_id', 'generator']).recovered.mean().unstack()     # 80 refs x 13 generators
gens, judges = list(W.columns), sorted(d.judge.unique())
rng = np.random.default_rng(20261123)
r = [np.corrcoef(W[p[:6]].mean(axis=1), W[p[6:]].mean(axis=1))[0, 1]
     for p in (rng.permutation(gens) for _ in range(5000))]
print('split-half r', np.mean(r), np.quantile(r, [.025, .975]))
rng = np.random.default_rng(7); r2 = []
for _ in range(4000):                                  # generators AND judges disjoint
    g, j = rng.permutation(gens), rng.permutation(judges)
    a = d[d.generator.isin(g[:6]) & d.judge.isin(j[:3])].groupby('ref_id').recovered.mean()
    b = d[d.generator.isin(g[6:]) & d.judge.isin(j[3:])].groupby('ref_id').recovered.mean()
    ab = pd.concat([a, b], axis=1).dropna()
    if len(ab) == 80: r2.append(np.corrcoef(ab.iloc[:, 0], ab.iloc[:, 1])[0, 1])
print('disjoint-judge r', np.mean(r2), np.quantile(r2, [.025, .975]))
c = d.drop_duplicates('generator').set_index('generator').country
print('US vs China r', np.corrcoef(W[[x for x in gens if c[x] == 'USA']].mean(axis=1),
                                   W[[x for x in gens if c[x] == 'China']].mean(axis=1))[0, 1])
k = (W >= .5).sum(axis=1); print('recovered by all 13:', (k == 13).sum(), ' by none:', (k == 0).sum())

import pathlib,json
out=pathlib.Path(__file__).resolve().parents[2]/"results/paper_analyses"; out.mkdir(parents=True,exist_ok=True)
summary={"split_half":{"seed":20261123,"replicates":5000,"mean_r":float(np.mean(r)),"central95":[float(x) for x in np.quantile(r,[.025,.975])]},"disjoint_judges":{"seed":7,"attempted":4000,"valid":len(r2),"mean_r":float(np.mean(r2)),"central95":[float(x) for x in np.quantile(r2,[.025,.975])]},"us_china_r":float(np.corrcoef(W[[x for x in gens if c[x]=="USA"]].mean(axis=1),W[[x for x in gens if c[x]=="China"]].mean(axis=1))[0,1]),"count_threshold_in_source":">=0.5","recovered_by_all":int((k==13).sum()),"recovered_by_none":int((k==0).sum()),"cells_at_exactly_half":int((W==.5).sum().sum())}
(out/"consistency.json").write_text(json.dumps(summary,indent=2)+"\n")
