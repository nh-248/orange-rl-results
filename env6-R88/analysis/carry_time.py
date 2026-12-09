import glob, numpy as np, sys
R='/home/eue/agri_ws/experiment_results/'
cond=sys.argv[1] if len(sys.argv)>1 else 'direct'
run={'direct':'rules_v6d','basket':'rules_v6'}[cond]
def collect(rev):
    out={}
    for d in sorted(glob.glob(f'{R}{rev}/option_logs/v6/{cond}/{run}/*/')):
        arm=d.rstrip('/').split('/')[-1]; rs=[];tr=[];pl=[];dp=[];ddt=[];plan=[]
        seen={}
        for f in sorted(glob.glob(d+'*.npz')):   # keep the newest file per seed
            z=np.load(f,allow_pickle=True); seen[int(z['seed'][0]) if len(z['seed']) else f]=f
        for f in seen.values():
            z=np.load(f,allow_pickle=True)
            m=z['ll_deposit'].astype(bool)
            rs+=list(z['ll_retreat_s'][m]); tr+=list(z['ll_traj_s'][m]); dp+=list(z['ll_dep_plan_s'][m]); ddt+=list(z['ll_dep_traj_s'][m]); plan+=list(z['ll_plan_s'][m])
        out[arm]=tuple(np.array(x,float) for x in (rs,tr,dp,ddt,plan))
    return out
n8=collect('env6-R88'); n6=collect('env6-R61')
print(f"[{cond}] per successful pick (ll_deposit): retreat_s (incl. descent in 6-R88), deposit plan, deposit traj; 6-R88 vs 6-R61")
A8=[];A6=[]
for arm in n8:
    a=n8[arm]; b=n6.get(arm)
    if b is None: continue
    A8.append(a); A6.append(b)
    f=lambda x: f"{np.nanmean(x):.2f}"
    print(f"  {arm:9s} n {len(a[0])}/{len(b[0])}  retreat {f(a[0])} vs {f(b[0])} (median {np.nanmedian(a[0]):.2f} vs {np.nanmedian(b[0]):.2f})  dep_plan {f(a[2])} vs {f(b[2])}  dep_traj {f(a[3])} vs {f(b[3])}  approach traj {f(a[1])} vs {f(b[1])}  approach plan {f(a[4])} vs {f(b[4])}")
c=lambda L,i: np.concatenate([x[i] for x in L])
r8,r6=c(A8,0),c(A6,0); d8=c(A8,2)+np.nan_to_num(c(A8,3)); d6=c(A6,2)+np.nan_to_num(c(A6,3))
print(f"ALL: retreat+descent {np.nanmean(r8):.2f} s vs retreat {np.nanmean(r6):.2f} s -> +{np.nanmean(r8)-np.nanmean(r6):.2f} s per pick; deposit (plan+carry) {np.nanmean(d8):.2f} vs {np.nanmean(d6):.2f}")
tot8=np.nanmean(r8)+np.nanmean(d8); tot6=np.nanmean(r6)+np.nanmean(d6)
print(f"release-side time per pick {tot8:.2f} vs {tot6:.2f} s: +{tot8-tot6:.2f} s; quantiles retreat 6-R88 {np.nanpercentile(r8,[10,50,90]).round(2)} 6-R61 {np.nanpercentile(r6,[10,50,90]).round(2)}")
