"""S1 offline estimate (6-R88 [direct] [full knowledge]): how would each order rule's fruit/h move if the
carry-down were taken out? Removes, per tree, each pick's extra release-side time over the rule's own 6-R61
mean retreat (6-R61 had no carry-down). Direct time only: it cannot see knock-on effects (the arm ending
lower before the next approach), which is what the S1 sim run measures."""
import json, glob, numpy as np
R='/home/eue/agri_ws/experiment_results/'; TAU=30; B=20000; rng=np.random.default_rng(0)
cv=json.load(open(R+'env6-R88/eval_v6_direct/eval_curves_v6_direct.json'))['curves']
def ret(rev,arm):
    out={}
    for f in sorted(glob.glob(f'{R}{rev}/option_logs/v6/direct/rules_v6d/{arm}/*.npz')):
        z=np.load(f,allow_pickle=True)
        if not len(z['seed']): continue
        m=z['ll_deposit'].astype(bool)
        out[int(z['seed'][0])]=(z['ll_retreat_s'][m]+np.nan_to_num(z['ll_dep_plan_s'][m]))   # newest file per seed wins
    return out
fph=lambda p,t: p.sum()*3600/(t.sum()+TAU*len(t))
S={}
for arm in cv:
    e=sorted(cv[arm],key=lambda x:x['seed']); seeds=[x['seed'] for x in e]
    p=np.array([x['outcomes']['picked'] for x in e],float); t=np.array([x['ep_time'] for x in e],float)
    r8=ret('env6-R88',arm); r6=ret('env6-R61',arm)
    r0=np.nanmean(np.concatenate(list(r6.values())))
    save=np.array([np.nansum(np.clip(r8.get(s,np.array([]))-r0,0,None)) for s in seeds])
    S[arm]=(p,t,t-save,save,r0)
idx=rng.integers(0,30,(B,30))
print("[direct] [full knowledge] 6-R88 V2 (rules_v6d): measured vs estimated without carry-down, tau 30 s")
pn,tn,un=S['nearest'][:3]
rows=[]
for arm,(p,t,u,s,r0) in S.items():
    d=fph(p,u)-fph(pn,un); lo,hi=np.percentile([fph(p[i],u[i])-fph(pn[i],un[i]) for i in idx],[2.5,97.5])
    rows.append((fph(p,u),arm))
    print(f"  {arm:9s} measured {fph(p,t):6.1f}  est. no carry-down {fph(p,u):6.1f} (+{fph(p,u)-fph(p,t):.1f}; {s.sum()/p.sum():.2f} s/pick removed, base retreat {r0:.2f})   - nearest {d:+6.1f} ({lo:+.1f} to {hi:+.1f})")
print("ranking measured:", [a for _,a in sorted(((fph(S[a][0],S[a][1]),a) for a in S),reverse=True)])
print("ranking estimate:", [a for _,a in sorted(rows,reverse=True)])
