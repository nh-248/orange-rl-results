"""POST-HOC descriptive follow-up to contact_rescore.py (sha 80656a3a710b8737), written AFTER seeing its output
(agri-ws-e1, 2026-12-06): how much of K_mid(shortest) is CARRY damage (held fruit hits fruit / unseen wood on the way
out), which neither the pose selector's approach choice nor the order controls directly, and the bound U recomputed on
the approach-side contacts only. Not a decision rule; the pre-set rule's reading stands."""
import sys; sys.argv = ['x']
exec(open('contact_rescore.py').read().split("\nfor cyc, runs in R137.items():")[0])
for cyc, runs in R137.items():
    cv = {k: sorted(curves('6-R137', v)['nearest'], key=lambda e: e['seed']) for k, v in runs.items()}
    A = {k: table(c) for k, c in cv.items()}
    w = W['mid']
    print(f'== [{cyc}] mid weights')
    for k, c in cv.items():
        carry = np.array([e['percept'].get('carry_contacts', 0) for e in c], float)
        cw = np.array([e['percept'].get('carry_wood_contacts', 0) for e in c], float)
        a = A[k]; T = a['t'].sum()
        Kc = w[0] * carry.sum() * 3600 / T
        print(f'  {k:6s} carry per 100 picks {100*carry.sum()/a["p"].sum():5.1f} (wood {100*cw.sum()/a["p"].sum():4.1f}); '
              f'K_mid {K(a, ALL, w):5.1f} = carry {Kc:5.1f} + approach {K(a, ALL, w) - Kc:5.1f}')
        if k == 'short':
            th = max(0.0, fph(A['oracle'], ALL) - fph(a, ALL))
            print(f'         U on approach-side contacts only: {K(a, ALL, w) - Kc:.1f} + {th:.1f} = {K(a, ALL, w) - Kc + th:.1f}')
