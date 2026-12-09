"""R92 re-paired with the V2 re-run (fine-tuned selector, eval_v6_direct_llv4d_ft), R96: fruit to fruit vs basket, same 30 validation trees, 6-R88 [full knowledge] (as R70 in 6-R61):
per rule and best rule vs best rule, until done, tau 30 s, ratio of sums, paired bootstrap over trees
(20,000). Also the lead's change from 6-R61 (difference in differences, paired by tree)."""
import json, numpy as np
R='/home/eue/agri_ws/experiment_results/'; TAU=30; B=20000; rng=np.random.default_rng(0)
def load(rev,cond):
    fn={'direct':'eval_v6_direct_llv4d_ft/eval_curves_v6_direct_llv4d_ft.json' if rev=='env6-R88' else 'eval_v6_direct/eval_curves_v6_direct.json','basket':'eval_v6/eval_curves_v6.json'}[cond]
    cv=json.load(open(R+rev+'/'+fn))['curves']; out={}
    for a,c in cv.items():
        c=sorted(c,key=lambda e:e['seed'])
        out[a]=(np.array([e['seed'] for e in c]),np.array([e['outcomes']['picked'] for e in c],float),np.array([e['ep_time'] for e in c],float))
    return out
fph=lambda p,t: p.sum()*3600/(t.sum()+TAU*len(t))
idx=rng.integers(0,30,(B,30))
def ci(f): return np.percentile([f(i) for i in idx],[2.5,97.5])
D8,B8,D6,B6=load('env6-R88','direct'),load('env6-R88','basket'),load('env6-R61','direct'),load('env6-R61','basket')
for X in (D8,B8,D6,B6):
    for a in X: assert (X[a][0]==D8['nearest'][0]).all()
best=lambda X: max(X,key=lambda a: fph(X[a][1],X[a][2]))
print("[direct] vs [basket] [full knowledge], 30 validation trees, until done, tau 30 s")
for rev,D,Bk in (('6-R88',D8,B8),('6-R61',D6,B6)):
    print(f"== {rev}")
    rows=[(a,a) for a in ('nearest','quickest','lam1.0','lam0.5','easiest','keystone','random') if a in D and a in Bk]+[(best(D),best(Bk))]
    for k,(ad,ab) in enumerate(rows):
        _,pd,td=D[ad]; _,pb,tb=Bk[ab]
        d=fph(pd,td)-fph(pb,tb); lo,hi=ci(lambda i: fph(pd[i],td[i])-fph(pb[i],tb[i]))
        lab=f"best ({ad} vs {ab})" if k==len(rows)-1 else ad
        print(f"  {lab:28s} direct {fph(pd,td):6.1f}  basket {fph(pb,tb):6.1f}  diff {d:+6.1f} ({lo:+.1f} to {hi:+.1f}) {100*d/fph(pb,tb):+.1f}%  time/tree {td.mean():.1f} vs {tb.mean():.1f}  picks {pd.sum():.0f} vs {pb.sum():.0f}")
print("== change of the lead, 6-R88 minus 6-R61 (paired by tree)")
for lab,(a8d,a8b,a6d,a6b) in {'nearest':('nearest',)*4,'best vs best':(best(D8),best(B8),best(D6),best(B6))}.items():
    L=lambda i,a,b,X,Y: fph(X[a][1][i],X[a][2][i])-fph(Y[b][1][i],Y[b][2][i])
    al=np.arange(30); d=L(al,a8d,a8b,D8,B8)-L(al,a6d,a6b,D6,B6)
    lo,hi=ci(lambda i: L(i,a8d,a8b,D8,B8)-L(i,a6d,a6b,D6,B6))
    print(f"  {lab:14s} lead 6-R88 {L(al,a8d,a8b,D8,B8):+.1f} vs 6-R61 {L(al,a6d,a6b,D6,B6):+.1f}: change {d:+.1f} ({lo:+.1f} to {hi:+.1f})")
stuck=[9008,9012,9017,9025]; keep=~np.isin(D8['nearest'][0],stuck); ii=np.where(keep)[0]; idk=ii[rng.integers(0,len(ii),(B,len(ii)))]
for ad,ab in (('nearest','nearest'),(best(D8),best(B8))):
    _,pd,td=D8[ad]; _,pb,tb=B8[ab]; d=fph(pd[keep],td[keep])-fph(pb[keep],tb[keep])
    lo,hi=np.percentile([fph(pd[i],td[i])-fph(pb[i],tb[i]) for i in idk],[2.5,97.5])
    print(f"  6-R88 without stuck trees {stuck}, {ad} vs {ab}: {d:+.1f} ({lo:+.1f} to {hi:+.1f})")
