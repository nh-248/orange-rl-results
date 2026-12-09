import re, numpy as np
B = np.load('/tmp/claude-1000/-home-eue-agri-ws/cd0e42c6-1270-443a-bf5a-f0bb22685065/scratchpad/diag/bag.npz')
jt = B['js_t'] * 1e-9; jp = B['js_p']; ct = B['cs_t'] * 1e-9; ce = B['cs_err']; cref = B['cs_ref']
o = np.argsort(jt); jt, jp = jt[o], jp[o]
# velocity from positions (the velocity field may be absent); 20 ms window
def speed(t, w=0.02):
    i0, i1 = np.searchsorted(jt, [t - w, t])
    if i1 - i0 < 2: return np.nan
    return float(np.max(np.abs(jp[i1 - 1] - jp[i0]) / max(jt[i1 - 1] - jt[i0], 1e-6)))
def disp(t0, t1):
    i0, i1 = np.searchsorted(jt, [t0, t1]); i1 = min(i1, len(jt) - 1)
    return float(np.max(np.abs(jp[i1] - jp[i0])))
def err(t):
    i = min(np.searchsorted(ct, t), len(ct) - 1); return float(np.max(np.abs(ce[i])))
L = open('/home/eue/agri_ws/experiment_results/diag_r121/env6-R119/supervise/diag_9008/moveit_1.log').read().splitlines()
ts = lambda s: (lambda m: float(m.group(1)) if m else None)(re.search(r'\[(\d{10}\.\d+)\]', s))
fin, dev, starts = [], [], []
last = None
for i, l in enumerate(L):
    t = ts(l)
    if t: last = t
    if 'Completed trajectory execution with status SUCCEEDED' in l: fin.append(t)
    if 'Starting trajectory execution' in l: starts.append(t)
    if 'start point deviates' in l:
        m = re.search(r"expected: ([-\d.e]+), current: ([-\d.e]+)", L[i + 2] if 'expected' in L[i + 2] else L[i + 1])
        dev.append((last, abs(float(m.group(1)) - float(m.group(2))) if m else np.nan))
fin = np.array(fin)
print('== deviation events (18): speed at the event, displacement over the previous 100 ms / 1 s, controller error, time since the previous SUCCEEDED execution ended')
for t, d in dev:
    k = np.searchsorted(fin, t) - 1; since = t - fin[k] if k >= 0 else np.nan
    print(f'  {t:.3f}  dev {d:.4f}  speed {speed(t):.3f} rad/s  moved 100ms {disp(t-0.1,t):.4f}  1s {disp(t-1,t):.4f}  ctrl err {err(t):.4f}  since end {since:6.2f} s')
print('== all executions that STARTED fine: speed and controller error at their start')
sp = np.array([speed(t) for t in starts]); er = np.array([err(t) for t in starts])
print(f'  n {len(starts)}  speed median {np.nanmedian(sp):.4f}  95% {np.nanpercentile(sp,95):.4f}  max {np.nanmax(sp):.3f}; ctrl err median {np.nanmedian(er):.4f} 95% {np.nanpercentile(er,95):.4f}')
print('== settling after each SUCCEEDED end: speed and controller error at +0, +0.1, +0.3, +1 s (medians, 95th pct)')
for dt in (0.0, 0.1, 0.3, 1.0):
    s = np.array([speed(t + dt) for t in fin]); e = np.array([err(t + dt) for t in fin])
    print(f'  +{dt:.1f} s: speed median {np.nanmedian(s):.4f} p95 {np.nanpercentile(s,95):.4f}; err median {np.nanmedian(e):.4f} p95 {np.nanpercentile(e,95):.4f}')
