"""WIN-RULE READING for the C1 (contact-aware) camera POSE SELECTOR (agri-ws-e1, 2026-12-06; AMENDED 2026-12-07 with
the contact guard, criterion 4). FROZEN (sha256 sent to agri-ws-17) BEFORE any C1 pose-selector result exists; the
first freeze (f21c0fe904fa6dc0, criteria 1-3) is superseded by this one, also before any such result. Rule: docs/DEPLOYMENT_METRICS.md, user-agreed 2026-12-06
("Yes, X = 10, Y = 5"). Pose level only; [camera], 6-R137, objective C1, nearest-first order, 60 trees 9000-9059.

ARMS (supervise/<run>/job.log -> 'curves saved to'), per cycle, each evaluated through run_contact_eval.py:
  learned  = the C1 pose selector, its END model (pre-named, as N5; not the best-on-validation copy)   c1_ll_<b|d>
  heuristics (the comparators): shortest (c1_rules_<b|d>, its 'nearest' curves), random (c1_rand_<b|d>)
  descriptive only (never a comparator): FK selector (c1_sel_<b|d>), oracle (c1_oracle_<b|d>: plans every pose with
  MoveIt, a headroom reference)
METRICS per arm (pooled over the 60 trees, tau = 30 s per tree):
  fruit/h       = sum picks * 3600 / sum (T + 30)
  marketable    = (sum picks - sum K) * 3600 / sum (T + 30),  K = contact cost per tree at the FROZEN C1 weights
                  (contact_aware.contact_events / contact_cost; must equal the tree's percept contact_cost)
  harvest frac. = sum picks / sum n_reach   (n_reach = the [camera] census count; the same census file for every arm,
                  so per-tree n_reach must agree across arms: asserted)
  guard count G = (firm fruit contacts + arm / gripper hits on PRIMARY wood) * 100 / sum picks, where firm fruit
                  contacts = the C1 firm events (contact_log firm + the held fruit on wood, carry_wood_contacts) and
                  primary-wood hits = wood_contact_log entries where 'approach' / 'envelope' whose touched segment kinds
                  include 0 (trunk) or 1 (scaffold). Laterals (kind 2) are left out of G (USER 2026-12-07: "we can
                  ignore secondary but not primary branches"); they stay priced in marketable fruit/h. The held fruit
                  on primary wood is a firm fruit contact already and counts once.
BEST HEURISTIC = the comparator with the higher marketable fruit/h point estimate (chosen on these trees; this
  favours the comparator). The SAME best heuristic is used in all four criteria.
DIFFERENCES learned - best: paired percentile bootstrap over trees (the same resampled tree set for every
  statistic), 20,000 resamples, seed 0, each statistic recomputed as a ratio of sums on the resample.
WIN, per cycle, ALL of:
  1. marketable fruit/h: 95% CI lower bound > 0   (the evidence of a gain)
  2. fruit/h: point-estimate difference >= -10   (a guard rail; X = 10 fruit/h)
  3. harvest fraction: point-estimate difference >= -0.05   (a guard rail; Y = 5 points)
  4. guard count G: point-estimate difference <= +5 per 100 picks   (contact guard; Z = 5; USER 2026-12-07,
     "Firm + primary, Z = 5": both throughput and contact frequency are measures of success)
  READING OF "not worse by more than" (USER 2026-12-06, "Point estimate"): the POINT ESTIMATE decides 2, 3 and 4. The
  CI-bound (non-inferiority) reading is printed beside it for transparency; it does not decide. (Reason: with 60 trees
  the 95% CI half-widths are ~4.4-5.5 harvest points and ~6-10.6 fruit/h, so the CI reading would fail a selector
  equal to the best heuristic, in fruit to fruit almost always; dry run on the old 6-R137 records. For G the bootstrap
  SD of the difference is ~4-6 per 100 picks: Z = 5 fails an equal selector by noise ~9-20% of the time, accepted.)
  Each cycle ([basket], [direct]) gets its own verdict; nothing is pooled across cycles.
Everything else printed (vs random / FK / oracle, the low / high weight sensitivity, contact events per 100 picks,
  motion totals) is DESCRIPTIVE.
GATES (abort, no verdict): env_revision 6-R137; META objective C1 with motion_log_version >= 2 and the frozen weights;
  seeds exactly 9000-9059 in every arm; percept contact_cost = the recomputed K per tree (1e-9).
--dry-run: runs the code on given non-C1 records (gates on objective / motion log off) to test it; prints DRY RUN
  on every line and gives no verdict.
Usage: python3 c1_win_rule.py            (or --dry-run learned=<run> shortest=<run> random=<run> [cycle=b|d])"""
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.environ.get('ORANGE_RL_SRC', '/home/eue/agri_ws/src/orange_rl'))   # motion_totals: motion log v2
from orange_rl import contact_aware as CA                                 # noqa: E402

BASE = '/home/eue/agri_ws/experiment_results/env6-R137/'
SEEDS = list(range(9000, 9060))
TAU, X, Y, Z, B, CONF = 30.0, 10.0, 0.05, 5.0, 20000, 0.95
FROZEN_W = dict(firm=0.30, wood=0.125, brush=0.025)
ARMS = dict(b=dict(learned='c1_ll_b', shortest='c1_rules_b', random='c1_rand_b', fk_selector='c1_sel_b',
                   oracle='c1_oracle_b'),
            d=dict(learned='c1_ll_d', shortest='c1_rules_d', random='c1_rand_d', fk_selector='c1_sel_d',
                   oracle='c1_oracle_d'))
COMPARATORS = ('shortest', 'random')
CYCLE = dict(b='[basket]', d='[direct]')
DRY = '--dry-run' in sys.argv
TAG = 'DRY RUN (not C1; no verdict) | ' if DRY else ''
assert CA.CONTACT_WEIGHTS == FROZEN_W and CA.OBJECTIVE_REVISION == 'C1'


def load(run):
    log = open(BASE + f'supervise/{run}/job.log', errors='replace').read()
    saved = re.findall(r'curves saved to (\S+)', log)
    if not saved:
        return None                                    # not finished (or stopped): treated as missing
    D = json.load(open(saved[-1]))
    meta = D.get('meta') or {}
    assert meta.get('env_revision') == '6-R137', (run, meta.get('env_revision'))
    if not DRY:
        ob = meta.get('objective') or {}
        assert ob.get('objective_revision') == 'C1' and ob.get('contact_weights') == FROZEN_W, (run, ob)
        assert int(ob.get('motion_log_version', 1)) >= 2, (run, 'motion log v1')
    c = sorted(D['curves']['nearest'], key=lambda e: e['seed'])
    assert [e['seed'] for e in c] == SEEDS, (run, [e['seed'] for e in c][:5], len(c))
    rows = []
    for e in c:
        pc = e['percept']
        k = CA.contact_cost(CA.contact_events(pc))
        if not DRY:
            assert abs(k - float(pc['contact_cost'])) < 1e-9, (run, e['seed'], k, pc['contact_cost'])
        rows.append((float(e['outcomes']['picked']), k, float(e['ep_time']) + TAU, float(e['n_reach']),
                     CA.contact_cost(CA.contact_events(pc), CA.SENSITIVITY_WEIGHTS['low']),
                     CA.contact_cost(CA.contact_events(pc), CA.SENSITIVITY_WEIGHTS['high']), guard_events(pc)))
    return np.array(rows), c


def primary_wood_hits(pc):
    """Arm / gripper contacts with primary wood (trunk 0 or scaffold 1) on the approach or the grasp envelope."""
    return sum(1 for x in (pc.get('wood_contact_log') or [])
               if x.get('where') in ('approach', 'envelope') and set(x.get('kinds') or []) & {0, 1})


def guard_events(pc):
    """G events of one tree: the C1 firm events + primary-wood hits by the arm / gripper."""
    return float(CA.contact_events(pc)[0] + primary_wood_hits(pc))


def stats(a, idx=None):
    """(fruit/h, marketable, harvest fraction, marketable low, marketable high, G per 100 picks) of rows a
    (optionally resampled)."""
    s = (a if idx is None else a[idx]).sum(axis=0)
    p, k, t, r, kl, kh, g = s
    return np.array([p * 3600 / t, (p - k) * 3600 / t, p / r, (p - kl) * 3600 / t, (p - kh) * 3600 / t,
                     100.0 * g / p])


def paired(a, b):
    rng = np.random.default_rng(0)
    n = len(a)
    idx = rng.integers(0, n, size=(B, n))
    d = np.array([stats(a, i) - stats(b, i) for i in idx])
    lo, hi = np.percentile(d, [100 * (1 - CONF) / 2, 100 * (1 + CONF) / 2], axis=0)
    return stats(a) - stats(b), lo, hi


def read(cyc, arms):
    print(f'== {TAG}{CYCLE[cyc]} [camera] 6-R137, objective C1, nearest-first, 60 trees: C1 pose selector win rule')
    data = {}
    for name, run in arms.items():
        got = load(run) if os.path.exists(BASE + f'supervise/{run}/job.log') else None
        if got is None:
            print(f'  {name}: {run} not found / no curves saved')
        else:
            data[name] = got
    for need in ('learned',) + COMPARATORS:
        if need not in data:
            print(f'  {TAG}NO VERDICT: {need} missing')
            return
    reach = {n: [e['n_reach'] for e in c] for n, (_a, c) in data.items()}
    same_reach = all(v == reach['learned'] for v in reach.values())
    print(f'  {TAG}n_reach per tree identical across arms: {same_reach}')
    if not same_reach and not DRY:
        print('  NO VERDICT: n_reach differs across arms (census not shared)')
        return
    for n, (a, c) in data.items():
        f, m, h, ml, mh, gg = stats(a)
        ev = np.sum([CA.contact_events(e['percept']) for e in c], axis=0)
        tot = [CA.motion_totals(e['percept']) for e in c]
        mt = (f'; motion {sum(x["tool_m"] for x in tot) / a[:, 0].sum():.2f} m tool path per pick'
              if all(x is not None for x in tot) else '; motion log v1 (no approach moves)')
        print(f'  {TAG}{n:12s} fruit/h {f:6.1f}  marketable {m:6.1f} (low {ml:6.1f}, high {mh:6.1f})  harvest '
              f'{100 * h:5.1f}%  guard G {gg:5.1f}  picks {int(a[:, 0].sum())}  per 100 picks: firm {100 * ev[0] / a[:, 0].sum():.1f}, '
              f'wood {100 * ev[1] / a[:, 0].sum():.1f}, brush {100 * ev[2] / a[:, 0].sum():.1f}{mt}')
    best = max(COMPARATORS, key=lambda n: stats(data[n][0])[1])
    print(f'  {TAG}best heuristic by marketable fruit/h: {best}')
    for comp in [best] + [n for n in data if n not in ('learned', best)]:
        d, lo, hi = paired(data['learned'][0], data[comp][0])
        role = 'DECIDES' if comp == best else 'descriptive'
        print(f'  {TAG}learned - {comp} ({role}): marketable {d[1]:+6.1f} [{lo[1]:+6.1f}, {hi[1]:+6.1f}]  fruit/h '
              f'{d[0]:+6.1f} [{lo[0]:+6.1f}, {hi[0]:+6.1f}]  harvest {100 * d[2]:+5.1f} [{100 * lo[2]:+5.1f}, '
              f'{100 * hi[2]:+5.1f}] pts  G {d[5]:+5.1f} [{lo[5]:+5.1f}, {hi[5]:+5.1f}] per 100 picks  (marketable low {d[3]:+.1f} [{lo[3]:+.1f}, {hi[3]:+.1f}], high '
              f'{d[4]:+.1f} [{lo[4]:+.1f}, {hi[4]:+.1f}])')
        if comp == best:
            c1, c2, c3, c4 = lo[1] > 0.0, lo[0] > -X, lo[2] > -Y, hi[5] < Z
            p2, p3, p4 = d[0] >= -X, d[2] >= -Y, d[5] <= Z
            print(f'  {TAG}criteria (DECIDE): 1 marketable CI > 0: {c1}; 2 fruit/h difference >= -{X:g}: {p2}; '
                  f'3 harvest difference >= -{100 * Y:g} pts: {p3}; 4 guard G difference <= +{Z:g} per 100 picks: {p4}')
            print(f'  {TAG}CI reading of 2 / 3 / 4 (does not decide): {c2} / {c3} / {c4}')
            if not DRY:
                print(f'  VERDICT {CYCLE[cyc]}: the C1 pose selector '
                      f'{"WINS" if (c1 and p2 and p3 and p4) else "does NOT win"} against the best heuristic ({best})')


if __name__ == '__main__':
    if DRY:
        kv = dict(x.split('=', 1) for x in sys.argv[1:] if '=' in x)
        cyc = kv.pop('cycle', 'b')
        read(cyc, kv)
    else:
        for cyc in ('b', 'd'):
            read(cyc, ARMS[cyc])
