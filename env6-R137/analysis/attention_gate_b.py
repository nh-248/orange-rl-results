"""ATTENTION ARM, GATE (b): is there ROUTE GAIN for a richer sequencer network to find? FROZEN before c1_rules_d's tsp arm
finished (agri-ws-17, 2026-12-07; ROBUSTNESS_PLAN "SEQUENCER NETWORK, DECIDED 2026-12-07").
User decisions 2026-12-07 (agri-ws-17's session): gate (b) uses MARKETABLE fruit/h ("Marketable (Recommended)"), the
currency of the C1 win rule's criterion 1; throughput is reported beside it, not used.

Data: c1_rules_d = [camera] [fruit to fruit] 6-R137, objective C1, pose rule SHORTEST, 60 trees 9000-9059 (run_contact_eval.py;
curves path from env6-R137/supervise/c1_rules_d/job.log, the last "curves saved to").
Statistic (as c1_win_rule.py fc73335f / c1_rules_summary.py): marketable fruit/h = (picks - C1 contact cost) * 3600 / sum(T + 30),
ratio of sums over trees; difference tsp - nearest; paired percentile bootstrap over trees, 20,000 resamples, seed 0, 95%.
PASS iff point difference >= +10 marketable fruit/h AND the 95% interval's lower bound > 0. Otherwise FAIL ("no route gain for
a richer network to find"). Gate (b) alone does not train anything: the attention arm also needs gate (a) (the count-fixed
Deep Sets order learner, SetQNetworkCount, fails its frozen win rule on criterion 1 or 2; a guard-only or harvest-only
failure does not trigger it).
Usage: attention_gate_b.py                 (the real reading)
       attention_gate_b.py --test <curves>  (pipeline test on another file with nearest + tsp arms; NOT a reading)"""
import json, re, sys
import numpy as np
from orange_rl import contact_aware as CA

R = '/home/eue/agri_ws/experiment_results/env6-R137/'
TAU, X, NB, SEED = 30, 10.0, 20000, 0
test = len(sys.argv) > 2 and sys.argv[1] == '--test'
if test:
    path = sys.argv[2]
else:
    path = re.findall(r'curves saved to (\S+)', open(R + 'supervise/c1_rules_d/job.log', errors='replace').read())[-1]
D = json.load(open(path)); C = D['curves']; meta = D['meta']
if not test:
    assert (meta.get('objective') or {}).get('objective_revision') == 'C1', meta.get('objective')
    assert meta.get('pose_rule') == 'shortest', meta.get('pose_rule')
    assert '_contact/' in path and 'direct' in path, path


def arr(a):
    c = sorted(C[a], key=lambda e: e['seed'])
    seeds = [e['seed'] for e in c]
    if not test:
        assert seeds == list(range(9000, 9060)), seeds
    p = np.array([e['outcomes']['picked'] for e in c], float)
    t = np.array([e['ep_time'] for e in c], float)
    k = np.array([CA.contact_cost(CA.contact_events(e.get('percept'))) for e in c], float)
    return seeds, p, t, k


fph = lambda p, t: p.sum() * 3600 / (t.sum() + TAU * len(t))
sn, pn, tn, kn = arr('nearest'); st, pt, tt, kt = arr('tsp')
assert sn == st, 'nearest and tsp trees differ'
n = len(sn)
idx = np.random.default_rng(SEED).integers(0, n, (NB, n))
dm = fph(pt - kt, tt) - fph(pn - kn, tn)
bm = np.array([fph(pt[i] - kt[i], tt[i]) - fph(pn[i] - kn[i], tn[i]) for i in idx])
lo, hi = np.percentile(bm, [2.5, 97.5])
dt = fph(pt, tt) - fph(pn, tn)
bt = np.array([fph(pt[i], tt[i]) - fph(pn[i], tn[i]) for i in idx])
lo2, hi2 = np.percentile(bt, [2.5, 97.5])
ok = dm >= X and lo > 0
print(('TEST (not a reading) ' if test else '') + f'== attention gate (b) [camera] [fruit to fruit] 6-R137 C1, {n} trees\n   file {path}')
print(f'nearest: marketable {fph(pn - kn, tn):.1f}, fruit/h {fph(pn, tn):.1f} | tsp: marketable {fph(pt - kt, tt):.1f}, fruit/h {fph(pt, tt):.1f}')
print(f'tsp - nearest MARKETABLE fruit/h {dm:+.1f} (95% {lo:+.1f} to {hi:+.1f})   [gate metric]')
print(f'tsp - nearest fruit/h (throughput) {dt:+.1f} (95% {lo2:+.1f} to {hi2:+.1f})   [reported only]')
print(f'GATE (b): {"PASS" if ok else "FAIL"} (needs >= +{X:.0f} marketable fruit/h and lower bound > 0)'
      + ('' if ok else ' -> no route gain for a richer network to find'))
