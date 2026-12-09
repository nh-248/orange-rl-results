import numpy as np
B = np.load('/tmp/claude-1000/-home-eue-agri-ws/cd0e42c6-1270-443a-bf5a-f0bb22685065/scratchpad/diag/bag.npz')
jt = B['js_t'] * 1e-9; js = B['js_s']; jp = B['js_p']; ct = B['cs_t'] * 1e-9; cr = B['cs_ref']; ce = B['cs_err']
o = np.argsort(jt); jt, js, jp = jt[o], js[o], jp[o]
print('sim stamps look like', js[:2], ' wall', jt[:2])
def rtf(t0, t1):
    i0, i1 = np.searchsorted(jt, [t0, t1]); return (js[i1-1] - js[i0]) / (jt[i1-1] - jt[i0]), i1 - i0
# overall shaking metric per 0.5 s window across the whole run
W = 0.5; t = jt[0]; rows = []
while t + W < jt[-1]:
    i0, i1 = np.searchsorted(jt, [t, t + W])
    if i1 - i0 > 10:
        k0, k1 = np.searchsorted(ct, [t, t + W])
        refmove = np.abs(cr[k1-1] - cr[k0]).max() if k1 > k0 else np.nan
        err = np.abs(ce[k0:k1]).max() if k1 > k0 else np.nan
        r = (js[i1-1] - js[i0]) / (jt[i1-1] - jt[i0])
        rows.append((t, err, refmove, r, i1 - i0))
    t += W
R = np.array(rows)
hold = R[:, 2] < 1e-4           # the controller's reference is not moving (holding a pose)
shake = hold & (R[:, 1] > 0.02)
print(f'windows {len(R)}; holding {hold.sum()}; holding but error > 0.02 rad (shaking) {shake.sum()} ({shake.sum()/hold.sum():.1%} of holding)')
print(f'real-time factor: median {np.median(R[:,3]):.2f}; while shaking {np.median(R[shake,3]):.2f}; holding still {np.median(R[hold & ~shake,3]):.2f}')
print(f'joint_states msgs per 0.5 s: median {np.median(R[:,4]):.0f}; shaking {np.median(R[shake,4]):.0f}')
# episodes of shaking: contiguous windows
ep = []; cur = None
for (t, e, rm, r, n), s in zip(R, shake):
    if s and cur is None: cur = [t, t, e]
    elif s: cur[1] = t; cur[2] = max(cur[2], e)
    elif cur is not None: ep.append(cur); cur = None
print(f'shaking episodes: {len(ep)}; durations s: {[round(b - a + W, 1) for a, b, _ in ep][:40]}')
print('episode start times (wall):', [round(a, 1) for a, _, _ in ep][:40])
