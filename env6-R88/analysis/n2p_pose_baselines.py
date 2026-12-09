"""N2p (6-R88, [full knowledge]): the pose selectors (R90; and the R95 fine-tuned fruit-to-fruit selector)
against a random legal pose and the shortest joint move, paired by tree on validation trees 9000-9029.
Pre-set rule (ROBUSTNESS_PLAN N2p): class of each contrast = above 0 / CI contains 0 / below 0;
6-R61 classes: basket random above, shortest contains 0; direct both contain 0. Any change in a cycle ->
V1h / V2h for that cycle on the user's go."""
import json, numpy as np
R = '/home/eue/agri_ws/experiment_results/'
TAU = 30; B = 20000; rng = np.random.default_rng(0)


def rows(f):
    d = json.load(open(R + f)); return {x['model']: x for x in (d if isinstance(d, list) else d.values())}


def arr(x):
    return (np.array(x['per_episode_cleared'], float), np.array(x['per_episode_time_s'], float),
            tuple(x['per_episode_spawned']), tuple(x['per_episode_reachable']))


fph = lambda p, t: p.sum() * 3600 / (t.sum() + TAU * len(t))
idx = rng.integers(0, 30, (B, 30))


def contrast(a, b):
    pa, ta, sa, ra = a; pb, tb, sb, rb = b
    assert sa == sb and ra == rb, 'trees differ'
    d = fph(pa, ta) - fph(pb, tb)
    v = np.array([fph(pa[i], ta[i]) - fph(pb[i], tb[i]) for i in idx])
    lo, hi = np.percentile(v, [2.5, 97.5])
    cls = 'above 0' if lo > 0 else ('below 0' if hi < 0 else 'CI contains 0')
    w = int((pa > pb).sum()); l = int((pa < pb).sum())
    return d, lo, hi, (v > 0).mean(), cls, f"{w}/{30 - w - l}/{l}"


def show(tag, x):
    p, t, s, r = x
    return f"{tag:22s} {fph(p, t):6.1f}  picks {p.sum():.0f}/{sum(r)}  time/tree {t.mean():5.1f} s"


b8 = rows('env6-R88/results_lowlevel_baselines.json')
b6 = rows('env6-R61/results_lowlevel_baselines.json')
SEL = {'basket': ('env6-R88/results_lowlevel_v4.json', 'lowlevel_v4', ''),
       'direct': ('env6-R88/results_lowlevel_v4d.json', 'lowlevel_v4d', '_direct')}
OLD = {'basket': 'random above 0, shortest CI contains 0', 'direct': 'random CI contains 0, shortest CI contains 0'}
for cyc, (f, m, suf) in SEL.items():
    sel = arr(rows(f)[m]); rnd = arr(b8[f'random_legal_pose{suf}_v4env']); sho = arr(b8[f'shortest_pose{suf}_v4env'])
    print(f"== [{cyc}] [full knowledge] 6-R88, tau 30 s, 30 validation trees")
    for tag, x in (('selector (R90)', sel), ('random legal pose', rnd), ('shortest joint move', sho)):
        print('  ' + show(tag, x))
    if cyc == 'direct':
        ft = arr(rows('env6-R88/results_lowlevel_v4d_ft.json')['lowlevel_v4d_ft'])
        print('  ' + show('fine-tuned (R95)', ft))
    out = []
    for name, base in (('random', rnd), ('shortest', sho)):
        d, lo, hi, P, cls, wtl = contrast(sel, base); out.append(f"{name} {cls}")
        print(f"  selector - {name:8s} {d:+6.1f} ({lo:+.1f} to {hi:+.1f}) P(>0) {P:.3f}  picks W/T/L {wtl}  class: {cls}")
    d, lo, hi, P, cls, wtl = contrast(sho, rnd)
    print(f"  shortest - random   {d:+6.1f} ({lo:+.1f} to {hi:+.1f}) P(>0) {P:.3f}")
    if cyc == 'direct':
        for name, base in (('random', rnd), ('shortest', sho), ('R90 selector', sel)):
            d, lo, hi, P, cls, wtl = contrast(ft, base)
            print(f"  fine-tuned - {name:12s} {d:+6.1f} ({lo:+.1f} to {hi:+.1f}) P(>0) {P:.3f}  picks W/T/L {wtl}  class: {cls}")
    print(f"  classes 6-R88: {', '.join(out)};  6-R61: {OLD[cyc]}")
    # 6-R88 vs 6-R61 for the baselines (same trees? 6-R88 census differs, so only unpaired figures)
    for k in (f'random_legal_pose{suf}_v4env', f'shortest_pose{suf}_v4env'):
        p, t, s, r = arr(b6[k]); print(f"  6-R61 {k:32s} {fph(p, t):6.1f}  picks {p.sum():.0f}/{sum(r)}")
