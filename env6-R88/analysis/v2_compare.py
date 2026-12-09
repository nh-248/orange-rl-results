import json, glob, sys, numpy as np
from collections import Counter
R='/home/eue/agri_ws/experiment_results/'
TAU=30; rng=np.random.default_rng(0); B=20000
cond=sys.argv[1] if len(sys.argv)>1 else 'direct'
fn={'direct':'eval_v6_direct/eval_curves_v6_direct.json','basket':'eval_v6/eval_curves_v6.json'}[cond]
new=json.load(open(R+'env6-R88/'+fn))['curves']; old=json.load(open(R+'env6-R61/'+fn))['curves']
def arr(cv):
    cv=sorted(cv,key=lambda e:e['seed'])
    return np.array([e['seed'] for e in cv]), np.array([e['outcomes']['picked'] for e in cv],float), np.array([e['ep_time'] for e in cv],float), cv
def fph(p,t): return p.sum()*3600/(t.sum()+TAU*len(t))
idx=rng.integers(0,30,(B,30))
def boot(f):
    v=np.array([f(i) for i in idx]); return np.percentile(v,[2.5,97.5])
print(f"== [{cond}] until done, tau 30 s: 6-R88 vs 6-R61 per rule (paired by tree)")
S={}
for arm in new:
    s8,p8,t8,c8=arr(new[arm]); 
    if arm not in old: print(arm,'not in 6-R61'); continue
    s6,p6,t6,c6=arr(old[arm]); assert (s8==s6).all()
    S[arm]=(p8,t8,p6,t6,c8,c6)
    d=fph(p8,t8)-fph(p6,t6); lo,hi=boot(lambda i: fph(p8[i],t8[i])-fph(p6[i],t6[i]))
    nr8=sum(e['n_reach'] for e in c8); nr6=sum(e['n_reach'] for e in c6)
    print(f"  {arm:9s} {fph(p8,t8):6.1f} vs {fph(p6,t6):6.1f}  diff {d:+6.1f} ({lo:+.1f} to {hi:+.1f})  picks {p8.sum():.0f} vs {p6.sum():.0f}  reach {nr8} vs {nr6}  time/tree {t8.mean():.1f} vs {t6.mean():.1f}  s/pick {t8.sum()/p8.sum():.2f} vs {t6.sum()/p6.sum():.2f}")
print("== rule - nearest within 6-R88 (until done) and same contrast in 6-R61")
pn8,tn8,pn6,tn6=S['nearest'][:4]
for arm in S:
    if arm=='nearest': continue
    p8,t8,p6,t6=S[arm][:4]
    d8=fph(p8,t8)-fph(pn8,tn8); lo,hi=boot(lambda i: fph(p8[i],t8[i])-fph(pn8[i],tn8[i]))
    d6=fph(p6,t6)-fph(pn6,tn6)
    print(f"  {arm:9s} 6-R88 {d8:+6.1f} ({lo:+.1f} to {hi:+.1f})   6-R61 {d6:+6.1f}")
best8=max(S,key=lambda a: fph(S[a][0],S[a][1])); best6=max(S,key=lambda a: fph(S[a][2],S[a][3]))
print(f"best rule 6-R88 {best8} {fph(S[best8][0],S[best8][1]):.1f}; 6-R61 {best6} {fph(S[best6][2],S[best6][3]):.1f}")
lo,hi=boot(lambda i: fph(S[best8][0][i],S[best8][1][i])-fph(S[best6][2][i],S[best6][3][i]))
print(f"  best vs best diff {fph(S[best8][0],S[best8][1])-fph(S[best6][2],S[best6][3]):+.1f} ({lo:+.1f} to {hi:+.1f})")
print("== health per rule 6-R88 (6-R61)")
keys=['escape_failed','escape_ok','end_stow_failed','exec_start_rejected','exec_start_retry_gave_up','release_high_drop','release_in_place','release_carry_down','release_carry_down_failed','release_to_basket','release_to_basket_failed','deposit_failed','deposit_ok','census_deadlock_fruit']
tot8=Counter(); tot6=Counter()
for arm in S:
    h8=Counter(); h6=Counter()
    for e in S[arm][4]: h8.update({k:v for k,v in e['health'].items() if isinstance(v,(int,float)) and k!='wall_s'})
    for e in S[arm][5]: h6.update({k:v for k,v in e['health'].items() if isinstance(v,(int,float)) and k!='wall_s'})
    tot8+=h8; tot6+=h6
    print(f"  {arm:9s} "+"  ".join(f"{k.replace('release_','rel_').replace('exec_start_','st_')}={h8.get(k,0)}({h6.get(k,0)})" for k in keys if h8.get(k,0) or h6.get(k,0)))
print("  TOTAL    "+"  ".join(f"{k}={tot8.get(k,0)}({tot6.get(k,0)})" for k in keys))
# stuck trees: trees with escape_failed>=3 or start_rejected>=10 in any rule
stuck=set()
for arm in S:
    for e in S[arm][4]:
        h=e['health']
        if h.get('escape_failed',0)>=3 or h.get('exec_start_retry_gave_up',0)>=3 or h.get('deposit_failed',0)>=3: stuck.add(e['seed'])
print("stuck trees 6-R88:", sorted(stuck))
keep=np.array([s not in stuck for s in sorted(e['seed'] for e in S['nearest'][4])])
if (~keep).any():
    print("== without the stuck trees (6-R88), rule - nearest")
    ii=np.where(keep)[0]; idk=ii[rng.integers(0,len(ii),(B,len(ii)))]
    for arm in S:
        if arm=='nearest': continue
        p8,t8=S[arm][:2]
        d=fph(p8[ii],t8[ii])-fph(pn8[ii],tn8[ii]); v=np.array([fph(p8[i],t8[i])-fph(pn8[i],tn8[i]) for i in idk]); lo,hi=np.percentile(v,[2.5,97.5])
        print(f"  {arm:9s} {d:+6.1f} ({lo:+.1f} to {hi:+.1f})")
