"""Calibration runs of the fruit-to-fruit order learner (chain_o2: o1_cal_d 9000-9059 + o1_cal_d_x 9400-9459), [camera]
6-R137, objective C1, the C1 SELECTOR executing the poses (ledger R150), live forecast K = 3, nearest-first and lam1.0.
DESCRIPTIVE summary for ledger R151 (agri-ws-17, 2026-12-14). Per arm, on 120 trees and on each 60-tree half: fruit/h,
marketable fruit/h (picks - C1 cost), harvest fraction, contact events per 100 picks (F / W / B, C1 definition), attempts
ended by contact per 100 picks, motion per pick (tool path m, joint rad, motion s); lam1.0 - nearest paired percentile
bootstrap over trees (20,000, seed 0, ratio of sums, tau 30). Beside R147 (the same rules on 9000-9059 with SHORTEST poses).
Usage: c1_cal_summary.py"""
import json
import re

import numpy as np
from orange_rl import contact_aware as CA

R = '/home/eue/agri_ws/experiment_results/env6-R137/'
TAU = 30


def load(run):
    p = re.findall(r'curves saved to (\S+)', open(R + f'supervise/{run}/job.log', errors='replace').read())[-1]
    return p, json.load(open(p))['curves']


fph = lambda p, t: p.sum() * 3600 / (t.sum() + TAU * len(t))
pa, A = load('o1_cal_d')
pb, Bx = load('o1_cal_d_x')
print(f'== o1_cal_d + o1_cal_d_x [direct] [camera] 6-R137 C1, the C1 selector executing, live K 3\n   {pa}\n   {pb}')
arr = {}
for arm in ('nearest', 'lam1.0'):
    for name, c in (('120', sorted(A[arm] + Bx[arm], key=lambda e: e['seed'])), ('9000-9059', sorted(A[arm], key=lambda e: e['seed'])),
                    ('9400-9459', sorted(Bx[arm], key=lambda e: e['seed']))):
        p = np.array([e['outcomes']['picked'] for e in c], float); t = np.array([e['ep_time'] for e in c], float)
        k = np.array([CA.contact_cost(CA.contact_events(e['percept'])) for e in c])
        ev = np.array([CA.contact_events(e['percept']) for e in c], float).sum(0)
        ended = sum(e['outcomes'].get('contact', 0) for e in c); reach = sum(e['n_reach'] for e in c)
        mt = [m for m in (CA.motion_totals(e['percept']) for e in c) if m]
        P = p.sum()
        print(f'  {arm:8s} {name:10s} ({len(c):3d} trees): fruit/h {fph(p, t):6.1f}  marketable {fph(p - k, t):6.1f}  harvest '
              f'{P / reach:.3f} | F/W/B per 100 picks {100 * ev[0] / P:5.1f} / {100 * ev[1] / P:5.1f} / {100 * ev[2] / P:5.1f}  '
              f'ended {100 * ended / P:4.1f} | per pick {sum(m["tool_m"] for m in mt) / P:.2f} m, {sum(m["joint_rad"] for m in mt) / P:.1f} rad, '
              f'{sum(m["dur_s"] for m in mt) / P:.2f} s')
        arr[(arm, name)] = (p, t, k)
for name, n in (('120', 120), ('9000-9059', 60), ('9400-9459', 60)):
    (pl, tl, kl), (pn, tn, kn) = arr[('lam1.0', name)], arr[('nearest', name)]
    idx = np.random.default_rng(0).integers(0, n, (20000, n))
    for lab, f in (('fruit/h', lambda i: fph(pl[i], tl[i]) - fph(pn[i], tn[i])),
                   ('marketable', lambda i: fph(pl[i] - kl[i], tl[i]) - fph(pn[i] - kn[i], tn[i]))):
        v = np.array([f(i) for i in idx]); lo, hi = np.percentile(v, [2.5, 97.5])
        print(f'  lam1.0 - nearest {lab:10s} {name:10s}: {f(np.arange(n)):+6.1f} (95% {lo:+.1f} to {hi:+.1f})')
print('  R147 (SHORTEST poses, 9000-9059): nearest 163.2 / 150.6 marketable; lam1.0 168.7 / 156.6; lam1.0 - nearest marketable +6.0 (-6.1 to +17.8)')
