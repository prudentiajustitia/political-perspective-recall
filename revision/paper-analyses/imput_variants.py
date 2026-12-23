"""Sensitivity of the human-like re-scoring (Appendix D.4) to how an imputed 'another reference' is drawn.
marginal  : as in the paper (topic distribution of human labels, excluding r*, ignoring the cell)
avoid     : duplicate-avoiding: exclude references already held by the cell's other outputs (current labels); fall back to marginal if none left
calibrated: with prob q (estimated in each replicate from the annotated items: share of human 'other' matches that hit a reference
            covered by the panel labels of the cell's other outputs) draw from covered refs, else from uncovered refs
Stratified by band x setting, 1,000 replicates, same seed and resampling as review-2/analyses/recall_stratified.py."""
import collections, sys, pathlib, numpy as np, pandas as pd
ROOT=pathlib.Path(__file__).resolve().parents[2]
MODE=sys.argv[1]; REPS=int(sys.argv[2]) if len(sys.argv)>2 else 1000
if MODE not in {"marginal", "avoid", "calibrated"} or REPS < 1: raise ValueError("Choose marginal, avoid or calibrated with a positive replicate count")
rng=np.random.default_rng(20261128)
F=pd.read_csv(ROOT/"data/human_audit/output_key.csv",encoding="utf-8-sig")
S=pd.read_csv(ROOT/"data/human_audit/sample_key.csv",encoding="utf-8-sig")[["sample_id","item_id"]]
ann=pd.read_csv(ROOT/"data/human_audit/annotations_320.csv",encoding="utf-8-sig")
hcols=["anotattor_1","anotattor_2"]
F=F.merge(S.merge(ann[["sample_id"]+hcols],on="sample_id"),on="item_id",how="left")
def band(v):
    v=[int(x) for x in str(v).split()]; nz=collections.Counter(x for x in v if x>0)
    if not nz: return 0,"none"
    top=max(nz.values()); r=min(x for x,k in nz.items() if k==top); s=top/len(v)
    return r,("all" if s==1 else "half+" if s>=.5 else "under_half")
F[["rstar","band"]]=pd.DataFrame([band(v) for v in F.panel_votes],index=F.index)
F["arm"]=np.where(F.topic_id.str.endswith("weird"),"weird","serbian")
F["cell"]=F.model+"|"+F.topic_id
cells=F.cell.values; topics=F.topic_id.values
cell_idx={c:np.flatnonzero(cells==c) for c in np.unique(cells)}
pl=F.panel_label.values.astype(int)
other_cov=[set(pl[j] for j in cell_idx[cells[i]] if j!=i and pl[j]>0) for i in range(len(F))]
cal_idx=np.flatnonzero(F[hcols].notna().any(axis=1).values)
def recall(lab):
    d=pd.DataFrame({"cell":cells,"arm":F.arm,"lab":lab})
    g=d.groupby("cell"); rec=g.lab.apply(lambda x: len(set(x[x>0]))/5); arm=g.arm.first()
    dup=g.lab.apply(lambda x: ((x>0).sum()-len(set(x[x>0])))/5); un=g.lab.apply(lambda x:(x==0).sum()/5)
    w,s=rec[arm=="weird"].mean(),rec[arm=="serbian"].mean()
    return rec.mean(),w,s,w-s,un.mean(),dup.mean()
def one_human(idx):
    return {i:int([F.at[i,c] for c in hcols if not pd.isna(F.at[i,c])][rng.integers(2) if not pd.isna(F.at[i,hcols[1]]) else 0]) for i in idx}
panel=recall(pl); res=[]; qs=[]
alternative_draws=0; avoid_fallback_draws=0; avoid_draws_to_covered=0
for rep in range(REPS):
    boot=np.concatenate([rng.choice(g,len(g)) for _,g in pd.Series(cal_idx).groupby(topics[cal_idx])])
    hl=one_human(np.unique(boot))
    cb=F.loc[boot,["topic_id","rstar","band","arm"]].copy(); cb["h"]=[hl[i] for i in boot]; cb["i"]=boot
    cb["kind"]=np.where(cb.h==0,"zero",np.where((cb.band!="none")&(cb.h==cb.rstar),"rstar","other"))
    P={b:g.kind.value_counts(normalize=True).reindex(["rstar","zero","other"],fill_value=0).values for b,g in cb.groupby(["band","arm"])}
    tref={t:np.bincount(g.h[g.h>0],minlength=6)[1:]+1.0 for t,g in cb.groupby("topic_id")}
    o=cb[cb.kind=="other"]; q=np.mean([h in other_cov[i] for h,i in zip(o.h,o.i)]); qs.append(q)
    lab=np.full(len(F),-1)
    for i in hl: lab[i]=hl[i]
    for i in cal_idx:
        if lab[i]<0: lab[i]=one_human([i])[i]
    for i in range(len(F)):
        if lab[i]>=0: continue
        b,r=F.at[i,"band"],F.at[i,"rstar"]; p=P[(b,F.at[i,"arm"])].copy()
        if b=="none": p=np.array([0,p[1],p[0]+p[2]])
        k=rng.choice(3,p=p/p.sum())
        if k==0: lab[i]=r; continue
        if k==1: lab[i]=0; continue
        alternative_draws+=1
        w=tref[topics[i]].copy()
        if r>0: w[r-1]=0
        if MODE=="avoid":
            cur=set(lab[j] if lab[j]>=0 else pl[j] for j in cell_idx[cells[i]] if j!=i)-{0}
            w2=w.copy(); 
            for c in cur: w2[c-1]=0
            if w2.sum()>0: w=w2
            else: avoid_fallback_draws+=1
        elif MODE=="calibrated":
            cov=other_cov[i]; m=np.array([k+1 in cov for k in range(5)])
            wc,wu=w*m,w*~m
            if wc.sum()>0 and wu.sum()>0: w=wc if rng.random()<q else wu
        lab[i]=1+rng.choice(5,p=w/w.sum())
        if MODE=="avoid" and lab[i] in cur: avoid_draws_to_covered+=1
    res.append(recall(lab))
R=np.array(res); qq=lambda x:(np.quantile(x,.025),np.quantile(x,.975))
print(MODE, REPS,"reps; mean q (share of human 'other' matches on covered refs) =",round(np.mean(qs),3))
print("panel     recall %.3f W %.3f S %.3f gap %+.1f  unmatched %.1f dup %.1f"%(panel[0],panel[1],panel[2],100*panel[3],100*panel[4],100*panel[5]))
m=R.mean(0); print("human-like recall %.3f [%.3f,%.3f] W %.3f S %.3f gap %+.1f  unmatched %.1f dup %.1f"%(m[0],*qq(R[:,0]),m[1],m[2],100*m[3],100*m[4],100*m[5]))
sh=100*(R[:,3]-panel[3]); print("gap shift %+.1f [%+.1f, %+.1f]"%(sh.mean(),*qq(sh)))

import json
out=ROOT/"results/human_audit/imputation_variants"/MODE; out.mkdir(parents=True,exist_ok=True)
pd.DataFrame(R,columns=["recall","recall_weird","recall_serbian","gap","unmatched","duplicates"]).to_csv(out/"replicates.csv",index=False)
summary={"mode":MODE,"seed":20261128,"replicates":REPS,"calibration":"band x setting","mean_calibrated_covered_rate":float(np.mean(qs)),"panel":list(panel),"mean":m.tolist(),"recall_ci95":[float(x) for x in qq(R[:,0])],"gap_shift_pp":float(sh.mean()),"gap_shift_ci95_pp":[float(x) for x in qq(sh)],"alternative_draws":alternative_draws,"avoid_fallback_draws":avoid_fallback_draws,"avoid_draws_to_covered":avoid_draws_to_covered}
(out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print("Saved replication artifacts; avoid fallback draws:",avoid_fallback_draws)
