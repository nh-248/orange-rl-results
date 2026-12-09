"""Reads `gz topic -e /gazebo/default/physics/contacts` on stdin; prints, with wall and sim time, every
CHANGE of the set of contacting collision pairs (ground-plane pairs dropped). R121 diagnostic."""
import re, sys, time
pairs, cur, prev, sim = set(), None, None, None
c1 = None
for line in sys.stdin:
    s = line.strip()
    m = re.match(r'collision1: "(.*)"', s)
    if m:
        c1 = m.group(1); continue
    m = re.match(r'collision2: "(.*)"', s)
    if m and c1 is not None:
        if 'ground_plane' not in c1 and 'ground_plane' not in m.group(2):
            pairs.add(tuple(sorted((c1, m.group(2)))))
        c1 = None; continue
    m = re.match(r'  sec: (\d+)', line)
    if m:
        sim = int(m.group(1))
    if s.startswith('time {') and cur is None:
        cur = True
    if s == '}' and cur:
        pass
    if line.startswith('time {'):
        # top-level time block (no indentation) = one message ended: report changes
        if pairs != prev:
            print(f'{time.time():.3f} sim~{sim} {len(pairs)} pairs: ' + '; '.join(' | '.join(p) for p in sorted(pairs)), flush=True)
            prev = set(pairs)
        pairs = set()
