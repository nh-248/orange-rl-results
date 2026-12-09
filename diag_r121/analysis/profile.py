import numpy as np
B = np.load('/tmp/claude-1000/-home-eue-agri-ws/cd0e42c6-1270-443a-bf5a-f0bb22685065/scratchpad/diag/bag.npz')
jt = B['js_t'] * 1e-9; jp = B['js_p']; ct = B['cs_t'] * 1e-9; ce = B['cs_err']; cr = B['cs_ref']
o = np.argsort(jt); jt, jp = jt[o], jp[o]
for T in (1795960093.623, 1795960068.38, 1795960773.922, 1795960248.607):
    print('== event', T, ' (t rel. to event: max joint speed over 50 ms, max |ctrl error|, max |ref - ref at end of approach|, which joint moves most)')
    tend = None
    for dt in np.arange(-3.6, 0.05, 0.2):
        t = T + dt
        i0, i1 = np.searchsorted(jt, [t - 0.05, t])
        if i1 - i0 < 2: continue
        v = np.abs(jp[i1 - 1] - jp[i0]) / (jt[i1 - 1] - jt[i0])
        k = min(np.searchsorted(ct, t), len(ct) - 1)
        print(f'  {dt:+.1f} s  speed {v.max():7.3f} (j{v.argmax()})  err {np.abs(ce[k]).max():.4f}  q {np.round(jp[i1-1],3)}')
