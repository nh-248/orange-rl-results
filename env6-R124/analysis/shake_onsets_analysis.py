"""R124 onset diagnostic (user 2026-11-29: "add a diagnostic ... to try and find out what it is"): what precedes the onsets
of the simulated arm's oscillation while holding. Input env6-R124/shake_onsets.jsonl (chain_fk_r124 + confirmation runs)."""
import collections, json, numpy as np
R = [json.loads(l) for l in open('/home/eue/agri_ws/experiment_results/env6-R124/shake_onsets.jsonl')]
HOME = np.array([0.0, -1.5707, 0.0, -1.5707, 0.0, 0.0])
print(f'onsets: {len(R)}; runs: {collections.Counter(r["argv"][:60] for r in R).most_common()}')
def phase(r):
    j = r['journal']
    wood = [x for x in j if x['kind'] == 'delete' and any(w in str(x.get('name')) for w in ('trunk', 'primary', 'feeder'))]
    if wood:
        return 'tree reset (wood deleted within 10 s)'
    if any(x['kind'] == 'hard_reset_home' for x in j):
        return 'home reset'
    if any(x['kind'] == 'delete' and 'orange' in str(x.get('name')) and x['dt'] > -3 for x in j):
        return 'fruit deleted within 3 s (pick)'
    if any(x['kind'] == 'spawn' for x in j):
        return 'spawn within 10 s (no wood delete)'
    if any(x['kind'] in ('movegroup_result', 'cartesian_exec_end', 'joint_path_exec_end') for x in j):
        return 'after a motion only'
    return 'no command in the last 10 s'
ph = collections.Counter(phase(r) for r in R)
print('phase:'); [print(f'  {k:40s} {v:4d} ({100 * v / len(R):.0f}%)') for k, v in ph.most_common()]
at_home = sum(1 for r in R if np.max(np.abs(np.array(r['q']) - HOME)) < 0.1)
print(f'arm at HOME (all joints within 0.1 rad): {at_home} ({100 * at_home / len(R):.0f}%)')
last = collections.Counter((r['journal'][-1]['kind'] if r['journal'] else None) for r in R)
print('last command before the onset:', last.most_common())
gap = [(-r['journal'][-1]['dt']) for r in R if r['journal']]
print(f'time from the last command to the onset: median {np.median(gap):.2f} s, 90% < {np.percentile(gap, 90):.2f} s')
sm = [r['since_motion_end'] for r in R]
print(f'time since the last motion ended: median {np.median(sm):.1f} s')
j = np.array([np.argmax(r['ptp_100ms']) for r in R])
names = ['shoulder_pan', 'shoulder_lift', 'elbow', 'wrist_1', 'wrist_2', 'wrist_3']
print('joint moving most:', collections.Counter(names[k] for k in j).most_common())
print(f'peak motion within 0.1 s: median {np.median([max(r["ptp_100ms"]) for r in R]):.3f} rad, max {max(max(r["ptp_100ms"]) for r in R):.3f}')
# among tree resets: what comes last, the deletes or the spawns?
tr = [r for r in R if phase(r).startswith('tree reset')]
lk = collections.Counter(r['journal'][-1]['kind'] for r in tr)
print(f'tree-reset onsets: last command {lk.most_common()}')
