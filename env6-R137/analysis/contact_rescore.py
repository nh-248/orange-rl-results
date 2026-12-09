"""CONTACT RESCORING, step 1 (agri-ws-e1, 2026-12-06; user 2026-12-06: "Agreed" / "go ahead" / weight range "agree,
rather guesstimating but a good place to start"). OFFLINE, existing logs only, no simulator. Written and frozen (sha in
the message to agri-ws-17 / ROBUSTNESS_PLAN) BEFORE any rescored number was seen.

QUESTION: is there enough room in "marketable fruit per hour" for a contact-aware retrain (pose selector + camera
sequencer, new objective revision) to be worth it?

CONTACT EVENTS (per tree, from the event logs, non-overlapping; 6-R119 definitions, thresholds PROVISIONAL until the rig
test Q21d; the firm / brush split is N12: a fruit pushed past its stem give, or with wood behind it, or with a
neighbour that is itself wood-backed, is FIRM; otherwise it swings away = BRUSH):
  F  firm fruit damage  = percept.contact_log entries with firm=True (approach path + grasp envelope)
                          + held-fruit contacts on the carry (carry_contacts, i.e. the held fruit hits a fruit firmly
                          or hits unseen wood: carry_contacts - carry_wood_contacts fruit, carry_wood_contacts wood)
  W  wood contacts      = percept.wood_contact_log entries where 'approach' or 'envelope' (the gripper / arm hits
                          unseen wood: tree / gripper damage, not fruit damage; carry wood is in F)
  B  brushes            = percept.contact_log entries with firm=False
  (also printed, not scored: attempts ENDED by a contact = outcomes.contact; NOTE: l1p_read.py's and
   n5_contacts_posthoc.py's "firm fruit" column is THIS count (fruit or wood), not firm fruit contacts.)

METRIC: marketable fruit/h  M_w = (sum picks - sum(cF*F + cW*W + cB*B)) * 3600 / sum(T + 30 s), weights w in fruit:
  low  (0.10, 0.05,  0.00)   mid (0.30, 0.125, 0.025)   high (0.50, 0.20, 0.05)     [cF, cW, cB]
  contact cost K_w = sum(cF*F + cW*W + cB*B) * 3600 / sum(T + 30)  (fruit/h lost to contacts), so M_w = fruit/h - K_w.

PRE-SET DECISION RULE (per cycle; MID weights decide, low / high are sensitivity only):
  U = K_mid(shortest) + max(0, fruit/h(oracle) - fruit/h(shortest))     [6-R137, trees 9000-9059, nearest-first]
  = an UPPER BOUND on what any pose choice could add over the current low level (shortest, R142) in marketable fruit/h:
  every contact avoided at no time cost, plus the time oracle's lead (point estimates).
  GO (a contact-aware retrain is worth running, on the user's go) if U >= X = 10 fruit/h (the tie margin);
  otherwise NO-GO in that cycle: a contact-aware learner could not produce a detectable gain in M; contacts are then
  reported per arm as a second success metric, without retraining.
  (The bound is loose: the oracle is per-pick greedy and its own contacts are not zero. It is a ceiling, not a forecast.)

ALSO REPORTED (descriptive, no decision): per arm F / W / B per 100 picks, M at each weight set, harvest fraction
(picks / reachable, ratio of sums; reachable = the shared [camera] census), each with C - arm / arm - shortest and the
95% paired percentile bootstrap over trees (20,000, seed 0); legal poses per pose decision (option logs, ll_mask, 12
poses); and, SECONDARY (6-R124, its own revision, never pooled), the same contact cost for the camera ORDER rules
(cam_rules_b / cam_rules_d, nearest-first + the others, 60 trees)."""
import glob, json, os, re
import numpy as np

W = {'low': (0.10, 0.05, 0.00), 'mid': (0.30, 0.125, 0.025), 'high': (0.50, 0.20, 0.05)}
X = 10.0
BASE = '/home/eue/agri_ws/experiment_results/'
R137 = {'basket': dict(C='n5_c_b', sel='g1_sel_b', short='g1_short_b', rand='g1_rand_b', oracle='g1_oracle_b'),
        'fruit to fruit': dict(C='n5_c_d', sel='g1_sel_d', short='g1_short_d', rand='g1_rand_d', oracle='g1_oracle_d')}
R124 = {'basket': 'cam_rules_b', 'fruit to fruit': 'cam_rules_d'}
SEEDS = list(range(9000, 9060))
IDX = np.random.default_rng(0).integers(0, 60, (20000, 60))


def curves(rev, run):
    log = open(BASE + f'env{rev}/supervise/{run}/job.log', errors='replace').read()
    D = json.load(open(re.findall(r'curves saved to (\S+)', log)[-1]))
    assert D['meta'].get('env_revision') == rev, (run, D['meta'].get('env_revision'))
    return D['curves']


def events(e):
    p = e.get('percept') or {}
    cl, wl = p.get('contact_log', []), p.get('wood_contact_log', [])
    F = sum(1 for x in cl if x['firm']) + p.get('carry_contacts', 0)
    Wd = sum(1 for x in wl if x['where'] in ('approach', 'envelope'))
    B = sum(1 for x in cl if not x['firm'])
    assert B == p.get('brushes', 0), (e['seed'], B, p.get('brushes'))
    assert sum(1 for x in wl if x['where'] == 'carry') == p.get('carry_wood_contacts', 0)
    return F, Wd, B


def table(c):
    c = sorted(c, key=lambda e: e['seed'])
    assert [e['seed'] for e in c] == SEEDS, len(c)
    ev = np.array([events(e) for e in c], float)
    return dict(p=np.array([e['outcomes']['picked'] for e in c], float),
                t=np.array([e['ep_time'] for e in c], float) + 30.0,
                reach=np.array([e['n_reach'] for e in c], float),
                ended=np.array([e['outcomes'].get('contact', 0) for e in c], float),
                F=ev[:, 0], W=ev[:, 1], B=ev[:, 2])


fph = lambda a, i: a['p'][i].sum() * 3600 / a['t'][i].sum()
K = lambda a, i, w: (w[0] * a['F'][i] + w[1] * a['W'][i] + w[2] * a['B'][i]).sum() * 3600 / a['t'][i].sum()
M = lambda a, i, w: fph(a, i) - K(a, i, w)
per100 = lambda a, i, k: 100 * a[k][i].sum() / max(a['p'][i].sum(), 1)
harvest = lambda a, i: a['p'][i].sum() / max(a['reach'][i].sum(), 1)
ALL = np.arange(60)


def ci(f, a, b):
    v = np.array([f(a, i) - f(b, i) for i in IDX])
    lo, hi = np.percentile(v, [2.5, 97.5])
    return f'{f(a, ALL) - f(b, ALL):+6.1f} ({lo:+6.1f} to {hi:+6.1f})' + ('  *' if lo > 0 or hi < 0 else '')


def legal_poses(cyc, run):
    d = 'basket_perception_touch' if cyc == 'basket' else 'direct_perception_touch'
    latest = {}
    for f in glob.glob(BASE + f'env6-R137/option_logs/v6/{d}/{run}/nearest/ep_*.npz'):
        s = int(os.path.basename(f).split('_')[1])
        if s in SEEDS and (s not in latest or f > latest[s]):
            latest[s] = f
    n = []
    for f in latest.values():
        m = np.load(f, allow_pickle=True)['ll_mask'][:, :12]
        n += [int(r.sum()) for r in m if r.any()]
    n = np.array(n)
    return len(latest), n


for cyc, runs in R137.items():
    A = {k: table(curves('6-R137', v)['nearest']) for k, v in runs.items()}
    print(f'\n== [{cyc}] [camera] 6-R137, trees 9000-9059, nearest-first (pose arms)')
    print('  per 100 picks:   ' + '   '.join(f'{k}: F {per100(a, ALL, "F"):4.1f} W {per100(a, ALL, "W"):4.1f} '
                                         f'B {per100(a, ALL, "B"):4.1f} ended {per100(a, ALL, "ended"):4.1f}'
                                         for k, a in A.items()))
    print('  fruit/h          ' + '  '.join(f'{k} {fph(a, ALL):6.1f}' for k, a in A.items()))
    for wn, w in W.items():
        print(f'  K_{wn:4s} (lost)   ' + '  '.join(f'{k} {K(a, ALL, w):6.1f}' for k, a in A.items()))
        print(f'  M_{wn:4s}          ' + '  '.join(f'{k} {M(a, ALL, w):6.1f}' for k, a in A.items()))
    print('  harvest fraction ' + '  '.join(f'{k} {harvest(a, ALL):.3f}' for k, a in A.items()))
    s = A['short']
    for k in ('C', 'sel', 'rand', 'oracle'):
        print(f'  {k:6s} - short:  F/100 {ci(lambda a, i: per100(a, i, "F"), A[k], s)}  W/100 '
              f'{ci(lambda a, i: per100(a, i, "W"), A[k], s)}  B/100 {ci(lambda a, i: per100(a, i, "B"), A[k], s)}')
        print(f'                   M_mid {ci(lambda a, i: M(a, i, W["mid"]), A[k], s)}  harvest x100 '
              f'{ci(lambda a, i: 100 * harvest(a, i), A[k], s)}')
    for wn, w in W.items():
        U = K(s, ALL, w) + max(0.0, fph(A['oracle'], ALL) - fph(s, ALL))
        tag = ('GO' if U >= X else 'NO-GO') + (' <- DECIDES' if wn == 'mid' else ' (sensitivity)')
        print(f'  U_{wn:4s} = K(short) {K(s, ALL, w):.1f} + time headroom '
              f'{max(0.0, fph(A["oracle"], ALL) - fph(s, ALL)):.1f} = {U:.1f} fruit/h vs X {X:.0f}: {tag}')
    for k, run in runs.items():
        nt, n = legal_poses(cyc, run)
        if len(n):
            print(f'  legal poses per pose decision [{k}] ({nt} trees, {len(n)} decisions): mean {n.mean():.2f}, '
                  f'median {np.median(n):.0f}, exactly 1: {np.mean(n == 1):.0%}, 2-3: {np.mean((n >= 2) & (n <= 3)):.0%}, '
                  f'4+: {np.mean(n >= 4):.0%}')

print('\n== SECONDARY, 6-R124 (own revision, never pooled with 6-R137): camera ORDER rules, 60 trees')
for cyc, run in R124.items():
    Cv = curves('6-R124', run)
    A = {k: table(v) for k, v in Cv.items()}
    print(f'  [{cyc}] ' + '  '.join(f'{k}: fph {fph(a, ALL):.1f} K_mid {K(a, ALL, W["mid"]):.1f} '
                                     f'M_mid {M(a, ALL, W["mid"]):.1f}' for k, a in A.items()))
    n = A['nearest']
    for k in A:
        if k != 'nearest':
            print(f'      {k:9s} - nearest: M_mid {ci(lambda a, i: M(a, i, W["mid"]), A[k], n)}  '
                  f'F/100 {ci(lambda a, i: per100(a, i, "F"), A[k], n)}')
