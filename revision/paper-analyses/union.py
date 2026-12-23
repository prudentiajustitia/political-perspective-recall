import numpy as np, pandas as pd, itertools
import pathlib; OUT=pathlib.Path(__file__).resolve().parents[1]/'outputs'  # revision/outputs
jr=pd.read_csv(OUT/'judge_ref.csv')
g=jr.groupby(['generator','ref_id']).agg(rate=('recovered','mean'),country=('country','first'),arm=('arm','first')).reset_index()
gens=sorted(g.generator.unique()); refs=sorted(g.ref_id.unique())
R=g.pivot(index='generator',columns='ref_id',values='rate').loc[gens,refs]
arm=g.drop_duplicates('ref_id').set_index('ref_id').arm.loc[refs].values
ctry=g.drop_duplicates('generator').set_index('generator').country.loc[gens]
print('countries',ctry.value_counts().to_dict())
for rule,M in [('majority',(R>0.5).astype(int)),('any judge',(R>0).astype(int)),('judge-avg (expected)',R)]:
    M=M.values.astype(float); G=len(gens)
    out=[]
    for k in [1,2,3,5,8,13]:
        vals=[]
        for comb in itertools.combinations(range(G),k):
            sub=M[list(comb)]
            if rule.startswith('judge'):
                u=1-np.prod(1-sub,axis=0)  # prob at least one recovers if independent per judge draw (rough)
            else: u=sub.max(0)
            vals.append(u.mean())
        vals=np.array(vals); out.append(f"k={k}: {vals.mean():.3f} [{vals.min():.3f},{vals.max():.3f}]")
    print(rule,'|',' ; '.join(out))
# switching: for ordered pairs of models A,B (majority rule): share of A's misses that B recovers; overlap
M=(R>0.5).astype(int).values
sw=[];jac=[];agree=[]
for a,b in itertools.permutations(range(len(gens)),2):
    missA=M[a]==0
    if missA.sum(): sw.append(M[b][missA].mean())
    agree.append((M[a]==M[b]).mean())
print('majority: mean single recall',M.mean().round(3),'| share of A-missed refs recovered by B',np.mean(sw).round(3),'| ref-level agreement A vs B',np.mean(agree).round(3))
# by country: one US + one China
us=[i for i,x in enumerate(ctry) if x=='USA']; cn=[i for i,x in enumerate(ctry) if x=='China']
v=[M[[a,b]].max(0).mean() for a in us for b in cn]; print('US+CN pair union (majority)',np.mean(v).round(3))
v=[M[[a,b]].max(0).mean() for a,b in itertools.combinations(us,2)]; print('US+US pair union',np.mean(v).round(3))
# counts
cnt=M.sum(0); print('refs recovered by all',(cnt==13).sum(),'by none',(cnt==0).sum(),'by >=1',(cnt>0).sum(), 'by <=3 models',(cnt<=3).sum(),'by 1-12',((cnt>0)&(cnt<13)).sum())
print('per-model recall correlation w/ difficulty: refs recovered by <=2 models',(cnt<=2).sum())
# per arm union all 13
for a in ['weird','serbian']:
    print(a,'union13',M[:,arm==a].max(0).mean().round(3),'single',M[:,arm==a].mean().round(3))
print('--- baselines (majority rule)')
p=M.mean(0); pbar=M.mean()
for k in [2,3,5,13]:
    print(k,'indep-same-rate',round(1-(1-pbar)**k,3),'ref-specific rates indep',round(np.mean(1-(1-p)**k),3))
# B recovers share of A misses under independence with common rate = pbar; with ref-specific = sum p(1-p)/sum(1-p)
print('A-miss recovered by B: common-rate',round(pbar,3),'ref-specific',round((p*(1-p)).sum()/(1-p).sum(),3))
