"""RULES B and C for the camera ORDER LEARNER under C1 (docs/READING_RULES_DRAFT.md §2 and §2b; user decisions 2026-12-09:
Q4 gamma 0.95 for V8, Q5 the discounted C1 reward, Q6 threshold 10 and 120 trees, Q7 E11 on 120 trees with its own
rule, Q8 marketable, Q9 +4; written by agri-ws-17 2026-12-11, FROZEN before any of these runs exists; sha256 in
ROBUSTNESS_PLAN). [camera] 6-R137, objective C1, pose level SHORTEST, the Q10 forecast mode of the cycle.

TREES: 120 = 9000-9059 + 9400-9459 (never used before). An arm's curves come from two runs that together hold exactly
  these seeds: supervise/o1_<tag>_<c> (9000-9059) and supervise/o1_<tag>_<c>_x (9400-9459).
ARMS (each learner's model = its R111 snapshot chosen on 9200-9229 by marketable fruit/h, Q1: mode "select"):
  main     the average-reward order learner of Rule A, forecast per Q10       tag main  (selection: o1_sel_<c>)
  g<G>     the γ learner, --discounted --gamma G (Q5)                          tag g<G>  (selection: o1_sel_g<G>_<c>)
           [direct]: G = 0.8, 0.95, 0.99; [basket] (V8): G = 0.95
  e11      the forecast ablation (FORECAST_MODE off), same recipe as main      tag e11   (selection: o1_sel_e11_<c>)
METRIC marketable fruit/h (ratio of sums, tau 30), with fruit/h, harvest and G printed. Paired percentile bootstrap over
  the 120 trees, 20,000, seed 0, 95%.
RULE B (per gamma arm, per cycle): g<G> - main. DIFFERS if |point| >= 10 AND the 95% CI excludes 0 -> seed 1 for that G
  (and for main if not run). CLAIM "gamma changes the result" only if seed 1 has the same sign AND the two-seed
  difference (both seeds' trees pooled, paired by tree) has its 95% CI excluding 0. Otherwise "no effect of foresight
  larger than ~MDE" (the 80%-power MDE = 2.8 x bootstrap SE is printed beside every tie).
RULE C (per cycle): main - e11 >= +4 marketable fruit/h AND CI lower bound > 0 -> "the lower -> upper feedback loop
  pays" (seed 1 for both arms, the claim as Rule B). Otherwise "no effect of the forecast larger than ~MDE". Rule C is
  NOT run if the Q10 gate switched the forecast off (main would equal e11).
v2 (2026-12-12, RE-FROZEN before any data, replacing 983509c7): the pose level is the C1 SELECTOR (ledger R150: no
  pose_rule, low_level = the cycle's C1 END); names carry _k<K>_plsel; rho = c1_order_constants_<c>.json; main's halves
  are Rule A's o1_val_<c> + o1_val_<c>_x; harvest (CI) and the abandonment break-even c* are printed (user 2026-12-11).
GATES (abort): META env 6-R137, objective C1 frozen weights, motion log >= 2, the selector executing, order_c1 forecast mode
  (main and g<G>: the Q10 mode; e11: off), the 120 seeds exactly, n_reach identical across arms, cost recomputed (1e-9).
  MODEL = TRAINING (agri-ws-54 review): META order_c1.models = hier_v9if[g][d]pt_cnt_fc<mode>[_g<G>]_contact and its
  sidecar <models>_c1_meta.json: forecast_mode, forecast_k, pose_level selector, network SetDQNPolicyCount,
  objective_kind, gamma_per_10s = G, and rho = c1_order_constants_<c>.json for the average-reward arms.
MAIN's model and runs: its selection is Rule A's (c1_order_selection_<c>.json, one file); its 9000-9059 half is Rule A's
  o1_val_<c> + o1_val_<c>_x (Rule A's runs: the same model on the same 120 trees; no new run). Snapshot arms
  s<seed>@<step>, one seed per run.
Q10 off -> the main learner IS e11 (Rule C not run); in Rule B main then carries forecast 'off' as e11 does.
Usage: c1_order_rule_bc.py select <tag> b|d   |   c1_order_rule_bc.py B b|d   |   c1_order_rule_bc.py C b|d   |
       c1_order_rule_bc.py claim B|C <tag> b|d  (after seed 1: same sign + pooled CI excluding 0)
       [seed 1: add --seed1; runs o1_<tag>s1_<c>[_x], selections o1_sel_<tag>s1_<c>]"""
import json
import os
import re
import sys

import numpy as np
from orange_rl import contact_aware as CA

BASE = '/home/eue/agri_ws/experiment_results/env6-R137/'
AN = BASE + 'analysis/'
T120 = list(range(9000, 9060)) + list(range(9400, 9460))
SEL = list(range(9200, 9230))
TAU, NB = 30.0, 20000
FROZEN_W = dict(firm=0.30, wood=0.125, brush=0.025)
GAMMAS = dict(d=('0.8', '0.95', '0.99'), b=('0.95',))
assert CA.CONTACT_WEIGHTS == FROZEN_W and CA.OBJECTIVE_REVISION == 'C1'


def curves_file(run):
    log = BASE + f'supervise/{run}/job.log'
    if not os.path.exists(log):
        return None
    s = re.findall(r'curves saved to (\S+)', open(log, errors='replace').read())
    return s[-1] if s else None


def q10_mode(cyc):
    return json.load(open(AN + f'c1_q10_gate_{cyc}.json')).get('forecast_mode')


def q10_K(cyc):
    return int(json.load(open(AN + f'c1_q10_gate_{cyc}.json'))['K'])


END = dict(b='lowlevel_v4pt_contact_lambda0.0_seed0_final', d='lowlevel_v4dpt_contact_lambda0.0_seed0_final')


def check_meta(run, D, cyc, mode):
    m = D.get('meta') or {}
    ob = m.get('objective') or {}
    assert m.get('env_revision') == '6-R137', (run, m.get('env_revision'))
    assert ob.get('objective_revision') == 'C1' and ob.get('contact_weights') == FROZEN_W, (run, ob)
    assert int(ob.get('motion_log_version', 1)) >= 2, run
    assert 'pose_rule' not in m and m.get('low_level') == END[cyc], (run, m.get('pose_rule'), m.get('low_level'))
    oc = m.get('order_c1') or {}
    assert oc.get('forecast_mode') == mode and oc.get('forecast_k') == q10_K(cyc), (run, oc, mode)
    assert ('direct' in curves_file(run)) == (cyc == 'd'), run


def rows_of(c):
    out = []
    for e in c:
        pc = e['percept']
        k = CA.contact_cost(CA.contact_events(pc))
        assert abs(k - float(pc['contact_cost'])) < 1e-9, (e['seed'], k)
        wood = sum(1 for x in (pc.get('wood_contact_log') or [])
                   if x.get('where') in ('approach', 'envelope') and set(x.get('kinds') or []) & {0, 1})
        pk, nr = float(e['outcomes']['picked']), float(e['n_reach'])
        out.append((pk, k, float(e['ep_time']) + TAU, nr, float(CA.contact_events(pc)[0] + wood), max(nr - pk, 0.0)))
    return out


def stats(a, idx=None):
    p, k, t, r, g, left = (a if idx is None else a[idx]).sum(axis=0)
    return np.array([p * 3600 / t, (p - k) * 3600 / t, p / r, 100.0 * g / p, left * 3600 / t])


def mode_of(tag, cyc):
    return 'off' if tag.startswith('e11') else q10_mode(cyc)


def gamma_of(tag):
    m = re.match(r'^g([0-9.]+?)(s1)?$', tag)
    return m.group(1) if m else None


def selection_file(tag, cyc):
    return AN + (f'c1_order_selection_{cyc}.json' if tag == 'main' else f'c1_order_selection_{tag}_{cyc}.json')


def selected_arm(tag, cyc):
    return json.load(open(selection_file(tag, cyc)))['selected_arm']


def check_model(run, D, tag, cyc):
    mode, g = mode_of(tag, cyc), gamma_of(tag)
    models = ((D.get('meta') or {}).get('order_c1') or {}).get('models')
    want = ('hier_v9if' + ('g' if g else '') + ('d' if cyc == 'd' else '') + 'pt_cnt_fc' + mode
            + f'_k{q10_K(cyc)}_plsel' + (f'_g{g}' if g else '') + '_contact')
    assert models == want, (run, models, want)
    m = json.load(open(BASE + f'{models}_c1_meta.json'))
    assert m['forecast_mode'] == mode and m['network'] == 'SetDQNPolicyCount' and m['pose_level'] == 'selector', (run, m)
    assert int(m['forecast_k']) == q10_K(cyc), (run, m)
    assert m['objective_kind'] == ('discounted' if g else 'average_reward'), (run, m)
    assert m['gamma_per_10s'] == (float(g) if g else None), (run, m)
    if not g:
        const = json.load(open(AN + f'c1_order_constants_{cyc}.json'))
        assert abs(float(m['rho_fruit_per_h']) - float(const['rho_fruit_per_h'])) < 1e-9, (run, m, const)


def load_arm(tag, cyc):
    arm, mode = selected_arm(tag, cyc), mode_of(tag, cyc)
    rows, reach, seeds = [], [], []
    runs = (f'o1_val_{cyc}', f'o1_val_{cyc}_x') if tag == 'main' else (f'o1_{tag}_{cyc}', f'o1_{tag}_{cyc}_x')
    for run in runs:
        p = curves_file(run)
        if p is None:
            raise SystemExit(f'NO VERDICT: {run} has no curves')
        D = json.load(open(p))
        check_meta(run, D, cyc, mode)
        check_model(run, D, tag, cyc)
        c = sorted(D['curves'][arm], key=lambda e: e['seed'])
        rows += rows_of(c)
        reach += [e['n_reach'] for e in c]
        seeds += [e['seed'] for e in c]
    assert seeds == T120, (tag, seeds[:3], seeds[-3:], len(seeds))
    return np.array(rows), reach


def select(tag, cyc):
    if tag == 'main':
        raise SystemExit("main's selection is Rule A's (c1_order_rule_a.py select <c>): one file, no second reading")
    run = f'o1_sel_{tag}_{cyc}'
    D = json.load(open(curves_file(run)))
    check_meta(run, D, cyc, mode_of(tag, cyc))
    check_model(run, D, tag, cyc)
    arms = sorted((a for a in D['curves'] if re.match(r'^s\d+@\d+$', a)), key=lambda a: int(a.split('@')[1]))
    assert len({a.split('@')[0] for a in arms}) == 1, ('one seed per selection run', arms)
    res = []
    for arm in arms:
        c = sorted(D['curves'][arm], key=lambda e: e['seed'])
        assert [e['seed'] for e in c] == SEL, (arm, len(c))
        res.append((int(arm.split('@')[1]), arm, stats(np.array(rows_of(c)))[1]))
        print(f'  {tag} {cyc} {arm}: marketable {res[-1][2]:.1f}')
    best = max(res, key=lambda r: (r[2], -r[0]))
    json.dump(dict(tag=tag, cycle=cyc, selected_arm=best[1], marketable=best[2],
                   rule='highest marketable on 9200-9229 (Q1); ties -> earlier step'),
              open(selection_file(tag, cyc), 'w'), indent=1)
    print(f'  SELECTED {tag} {cyc}: {best[1]}')


def cstar_text(d, slope):
    """The break-even abandonment cost WITH its direction (agri-ws-54): marketable_c difference = d - c * slope."""
    if slope == 0 or d == 0 or np.sign(d) != np.sign(slope):
        return f'break-even c*: no flip in c >= 0 (difference {d:+.1f}, left-behind rate difference {slope:+.2f} per h)'
    c = d / slope
    where = 'in [0, 1]' if c <= 1 else 'beyond 1 fruit per left-behind fruit'
    if d > 0:
        return f"break-even c* = {c:.2f} ({where}): the learner's lead VANISHES for c > c*"
    return f'break-even c* = {c:.2f} ({where}): the learner LEADS for c > c*'


def compare(A, Bm, label):
    (a, ra), (b, rb) = A, Bm
    assert ra == rb, 'n_reach differs across arms'
    idx = np.random.default_rng(0).integers(0, len(a), (NB, len(a)))
    d = stats(a) - stats(b)
    bs = np.array([stats(a, i) - stats(b, i) for i in idx])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    mde = 2.8 * bs[:, 1].std()
    print(f'  {label}: marketable {d[1]:+6.1f} [{lo[1]:+6.1f}, {hi[1]:+6.1f}] (MDE80 {mde:.1f})  fruit/h {d[0]:+6.1f}  '
          f'HARVEST {100 * d[2]:+5.1f} pts [{100 * lo[2]:+5.1f}, {100 * hi[2]:+5.1f}]  G {d[3]:+5.1f}\n    abandonment '
          + cstar_text(d[1], d[4]))
    return d[1], lo[1], hi[1], mde


if __name__ == '__main__':
    s1 = '--seed1' in sys.argv
    args = [x for x in sys.argv[1:] if x != '--seed1']
    if args[0] == 'select':
        select(args[1], args[2])
        sys.exit(0)
    if args[0] == 'claim':                    # claim <B|C> <tag> <cycle>: seed 0 + seed 1, pooled, paired by tree
        rule, tag, cyc = args[1], args[2], args[3]
        x0, x1 = load_arm(tag, cyc), load_arm(tag + 's1', cyc)
        r0, r1 = load_arm('main', cyc), load_arm('mains1', cyc)
        if rule == 'C':                       # main - e11
            x0, r0, x1, r1 = r0, x0, r1, x1
        d0 = stats(x0[0])[1] - stats(r0[0])[1]
        d1 = stats(x1[0])[1] - stats(r1[0])[1]
        A, Bm = np.vstack([x0[0], x1[0]]), np.vstack([r0[0], r1[0]])
        n = len(x0[0])
        idx = np.random.default_rng(0).integers(0, n, (NB, n))
        both = np.hstack([idx, idx + n])      # a resampled tree brings both seeds' rows
        bs = np.array([stats(A, i)[1] - stats(Bm, i)[1] for i in both])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        dp = stats(A)[1] - stats(Bm)[1]
        claim = (np.sign(d0) == np.sign(d1)) and (lo > 0 or hi < 0)
        print(f'== CLAIM rule {rule} {tag} {cyc}: seed 0 {d0:+.1f}, seed 1 {d1:+.1f}, pooled {dp:+.1f} [{lo:+.1f}, {hi:+.1f}] '
              f'-> {"CLAIMED" if claim else "NOT claimed"} (same sign and pooled CI excluding 0)')
        sys.exit(0)
    which, cyc = args[0], args[1]
    sfx = 's1' if s1 else ''
    main = load_arm('main' + sfx, cyc)
    print(f'== RULE {which} [{"basket" if cyc == "b" else "direct"}] [camera] 6-R137 C1, 120 trees, seed {1 if s1 else 0}')
    if which == 'B':
        for g in GAMMAS[cyc]:
            d, lo, hi, mde = compare(load_arm(f'g{g}{sfx}', cyc), main, f'g{g} - main')
            differs = abs(d) >= 10 and (lo > 0 or hi < 0)
            print(f'  RULE B gamma {g}: {"DIFFERS -> seed 1 for this gamma" if differs else f"no difference shown (no effect larger than ~{mde:.0f})"}')
    elif which == 'C':
        if q10_mode(cyc) == 'off':
            raise SystemExit('Rule C not run: the Q10 gate switched the forecast off (main = e11)')
        d, lo, hi, mde = compare(main, load_arm(f'e11{sfx}', cyc), 'main - e11')
        ok = d >= 4 and lo > 0
        print(f'  RULE C: {"the lower -> upper feedback loop PAYS (seed 1 for both arms)" if ok else f"no effect of the forecast larger than ~{mde:.0f}"}')
