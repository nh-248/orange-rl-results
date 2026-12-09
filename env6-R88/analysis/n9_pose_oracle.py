"""N9 (6-R88, [full knowledge], pose level as N2p, both cycles): the pose oracle against the shortest joint
move, a random legal pose and the learned selectors, paired by tree on validation trees 9000-9029.
Oracle = before each attempt every legal pose's stand-off move is planned (plan only, off the clock), the
cheapest (plan + trajectory time) is executed with a fresh plan; falls back to the shortest rule when no
probe succeeds. Eval-only headroom bound, not a deployable rule.
Pre-set rule (ROBUSTNESS_PLAN N9), per cycle: H = oracle - shortest (fruit/h, tau 30 s, paired bootstrap,
20,000 resamples). 95% CI entirely below +5 -> CLOSED; entirely above +5 -> the selector under-performs;
otherwise inconclusive at 30 trees (user decides).
Per decision (from the oracle's own log): how often shortest / a random legal pose pick the oracle's pose,
and the extra stand-off time they would have cost where both were probed."""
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
    v = np.array([fph(pa[i], ta[i]) - fph(pb[i], tb[i]) for i in idx])
    lo, hi = np.percentile(v, [2.5, 97.5])
    w = int((pa > pb).sum()); l = int((pa < pb).sum())
    return fph(pa, ta) - fph(pb, tb), lo, hi, (v > 0).mean(), f"{w}/{30 - w - l}/{l}"


b = rows('env6-R88/results_lowlevel_baselines.json')
SEL = {'basket': (('env6-R88/results_lowlevel_v4.json', 'lowlevel_v4', 'selector (R90)'),),
       'direct': (('env6-R88/results_lowlevel_v4d.json', 'lowlevel_v4d', 'selector (R90)'),
                  ('env6-R88/results_lowlevel_v4d_ft.json', 'lowlevel_v4d_ft', 'fine-tuned (R98)'))}
for cyc, suf in (('basket', ''), ('direct', '_direct')):
    o = b[f'oracle_pose{suf}_v4env']; orc = arr(o)
    sho = arr(b[f'shortest_pose{suf}_v4env']); rnd = arr(b[f'random_legal_pose{suf}_v4env'])
    print(f"== [{cyc}] [full knowledge] 6-R88, pose level (nearest-first, until done), tau 30 s, 30 validation trees")
    lines = [('pose oracle (N9)', orc, o), ('shortest joint move', sho, b[f'shortest_pose{suf}_v4env']),
             ('random legal pose', rnd, b[f'random_legal_pose{suf}_v4env'])]
    sels = []
    for f, m, tag in SEL[cyc]:
        x = rows(f)[m]; sels.append((tag, arr(x))); lines.append((tag, arr(x), x))
    for tag, (p, t, s, r), x in lines:
        print(f"  {tag:20s} {fph(p, t):6.1f}  picks {p.sum():.0f}/{sum(r)}  time/tree {t.mean():5.1f} s"
              f"  attempts {x.get('planned_attempts', '?')}  plan success {x.get('planned_success_rate', float('nan')):.3f}"
              f"  plan fails/tree {x.get('plan_fails_per_episode', float('nan')):.2f}")
    d, lo, hi, P, wtl = contrast(orc, sho)
    verdict = ('CLOSED' if hi < 5 else 'SELECTOR UNDER-PERFORMS' if lo > 5 else 'INCONCLUSIVE at 30 trees')
    print(f"  H = oracle - shortest {d:+6.1f} ({lo:+.1f} to {hi:+.1f}) P(>0) {P:.3f}  picks W/T/L {wtl}  -> rule: {verdict}")
    for tag, x in [('random', rnd)] + sels:
        d, lo, hi, P, wtl = contrast(orc, x)
        print(f"  oracle - {tag:18s} {d:+6.1f} ({lo:+.1f} to {hi:+.1f}) P(>0) {P:.3f}  picks W/T/L {wtl}")
    # per decision
    dec = o['pose_rule']['decisions']; n = len(dec); fb = [e for e in dec if e['fallback']]
    ok = [e for e in dec if not e['fallback']]
    single = sum(1 for e in ok if len(e['legal']) == 1)
    multi = [e for e in ok if len(e['legal']) > 1]
    same = sum(1 for e in multi if e['oracle'] == e['shortest'])
    ex, sh_fail = [], 0; rnd_ex, rnd_fail = [], 0
    for e in multi:
        c = dict(zip(e['legal'], e['cost_s'])); best = c[e['oracle']]
        cs = c.get(e['shortest'])
        if cs is None: sh_fail += 1
        else: ex.append(cs - best)
        fin = [v for v in c.values() if v is not None]
        rnd_fail += sum(1 for v in c.values() if v is None) / len(c)
        rnd_ex.append(np.mean([v - best for v in fin]))
    nl = np.mean([len(e['legal']) for e in dec])
    print(f"  decisions {n} (legal poses per decision {nl:.1f}); fallback (no probe planned) {len(fb)} ({len(fb) / n:.0%});"
          f" only one legal pose {single}; contested {len(multi)}")
    if multi:
        print(f"  contested: shortest picked the oracle's pose {same}/{len(multi)} ({same / len(multi):.0%});"
              f" shortest's pose failed to plan {sh_fail} ({sh_fail / len(multi):.0%});"
              f" extra stand-off time when it planned: mean {np.mean(ex):.2f} s, median {np.median(ex):.2f} s, 90th pct {np.percentile(ex, 90):.2f} s")
        print(f"  contested, a random legal pose: fails to plan {rnd_fail / len(multi):.0%} of the time;"
              f" extra stand-off time when it plans: mean {np.mean(rnd_ex):.2f} s")
    print()
