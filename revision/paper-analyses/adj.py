import numpy as np, pandas as pd, itertools
import pathlib; OUT=pathlib.Path(__file__).resolve().parents[1]/'outputs'  # revision/outputs
jr=pd.read_csv(OUT/'judge_ref.csv')
c=pd.read_csv(OUT/'cells.csv')
X=pd.get_dummies(jr[['generator','judge','ref_id']],drop_first=False).astype(float)
# drop one judge and one ref dummy for identifiability
X=X.drop(columns=['judge_anthropic/claude-sonnet-5','ref_id_'+sorted(jr.ref_id.unique())[0]])
b,*_=np.linalg.lstsq(X.values,jr.recovered.values,rcond=None); B=dict(zip(X.columns,b))
je={j:B.get('judge_'+j,0.0) for j in jr.judge.unique()}
base=['google/gemini-3.1-pro-preview','openai/gpt-5.5','anthropic/claude-sonnet-5','deepseek/deepseek-v4-pro','moonshotai/kimi-k2.6']
basemean=np.mean([je[j] for j in base])
# offset per generator = mean judge effect over its observed decisions - base mean
off=jr.groupby('generator').judge.apply(lambda s: np.mean([je[j] for j in s])-basemean)
print((off*100).round(2).sort_values().to_string())
c['adj']=c.recall-c.generator.map(off)
print('adjusted model means'); print((c.groupby('display_name').adj.mean()).round(3).sort_values().to_string())
def pairdiff(df,col,g1,g2,key):
    a=df[df[key].isin(g1)].groupby(['pair','generator'])[col].mean().groupby('pair').mean()
    b=df[df[key].isin(g2)].groupby(['pair','generator'])[col].mean().groupby('pair').mean()
    return (a-b).values*100
def signflip(x):
    obs=abs(x.mean()); cnt=0
    for s in itertools.product([1,-1],repeat=len(x)): cnt+= abs((x*np.array(s)).mean())>=obs-1e-12
    return cnt/2**len(x)
def gapdf(df,col):
    p=df.pivot_table(index=['generator','pair'],columns='arm',values=col).reset_index(); p['g']=p.weird-p.serbian
    return p.merge(df.drop_duplicates('generator')[['generator','country','category']],on='generator')
for col in ['recall','adj']:
    print('==',col)
    us=['USA'];cn=['China']
    x=pairdiff(c,col,us,cn,'country'); p1=signflip(x)
    gd=gapdf(c,col); y=pairdiff(gd,'g',us,cn,'country'); p2=signflip(y)
    ps=sorted([p1,p2]); holm=[min(1,2*ps[0]),min(1,max(2*ps[0],ps[1]))]
    print(f'US-China overall {x.mean():+.2f} raw p {p1:.4f}; gap {y.mean():+.2f} raw p {p2:.4f}; Holm {holm}')
    cats={'F':['Frontier'],'L':['Larger open-weight'],'S':['Smaller open-weight'],'O':['Larger open-weight','Smaller open-weight']}
    print(c.category.unique())
    res=[]
    for n1,n2 in [('F','L'),('F','S'),('L','S'),('F','O')]:
        if n2=='O':
            # frontier vs all open: average across models within all open
            x=pairdiff(c,col,cats['F'],cats['O'],'category')
        else: x=pairdiff(c,col,cats[n1],cats[n2],'category')
        res.append((n1+'-'+n2,x.mean(),signflip(x)))
    ps=sorted(r[2] for r in res); 
    for r in res: print(f'  {r[0]} {r[1]:+.2f} raw p {r[2]:.4f}')
    # holm
    order=np.argsort([r[2] for r in res]); m=len(res); adj=[0]*m; run=0
    for i,idx in enumerate(order): run=max(run,(m-i)*res[idx][2]); adj[idx]=min(1,run)
    print('  holm',[round(a,4) for a in adj])

out=pathlib.Path(__file__).resolve().parents[2]/"results/paper_analyses"; out.mkdir(parents=True,exist_ok=True)
c.to_csv(out/"judge_adjusted_cells.csv",index=False)
off.rename("offset").to_csv(out/"judge_panel_offsets.csv")

# Added release export: the paper reports direct standardization separately
# from offset-corrected split-credit cells. Average fitted predictions over
# all 80 references and the five base judges, with equal weights.
import json
refmean=np.mean([B.get('ref_id_'+str(ref),0.0) for ref in sorted(jr.ref_id.unique())])
standardized=pd.Series({model:B['generator_'+model]+refmean+basemean
                        for model in jr.generator.unique()},name='common_scale')
scores=c.drop_duplicates('generator').set_index('generator')[['display_name','country','category']]
scores=scores.join(c.groupby('generator').recall.mean().rename('raw_split_credit'))
scores=scores.join(c.groupby('generator').adj.mean().rename('offset_corrected_split_credit'))
scores=scores.join(standardized)
scores.to_csv(out/"common_scale_model_scores.csv")
country=scores.groupby('country').common_scale.mean()
category=scores.groupby('category').common_scale.mean()
summary={
    'standardization':'Equal weights over 80 references and the five base judges',
    'common_scale_us_minus_china_pp':float(100*(country['USA']-country['China'])),
    'common_scale_frontier_minus_larger_pp':float(100*(category['Frontier']-category['Larger open-weight'])),
    'common_scale_frontier_minus_smaller_pp':float(100*(category['Frontier']-category['Smaller open-weight'])),
    'rank_correlation_with_raw_split_credit':float(scores.common_scale.corr(scores.raw_split_credit,method='spearman')),
    'max_absolute_change_from_raw_pp':float(100*(scores.common_scale-scores.raw_split_credit).abs().max()),
}
(out/"common_scale_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print('direct common-scale model predictions')
print(scores[['display_name','common_scale']].sort_values('common_scale').to_string(index=False))
