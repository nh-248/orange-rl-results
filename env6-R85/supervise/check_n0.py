"""N0 pass rule (pre-set, as R61's acceptance smoke): both smokes finished successfully with no
traceback; fruit to fruit: escape failures < 10% of escapes and end-stow failures < 5% of trees.
Exit 0 = pass."""
import ast, os, re, sys
D = os.path.expanduser('~/agri_ws/experiment_results/env6-R85/supervise')
ok = True
for run in ('smoke_ll4_r85', 'smoke_ll4d_r85'):
    sup = open(os.path.join(D, run, 'supervisor.log')).read()
    job = open(os.path.join(D, run, 'job.log')).read()
    fin = 'job finished successfully' in sup
    tb = job.count('Traceback')
    stats = [l for l in job.splitlines() if 'env stats this session' in l]
    st = ast.literal_eval(stats[-1][stats[-1].index('{'):]) if stats else {}
    trees = max(st.get('trees', 0), 1)
    e_ok, e_f = st.get('escape_ok', 0), st.get('escape_failed', 0)
    esc = e_f / max(e_ok + e_f, 1)
    stow = st.get('end_stow_failed', 0) / trees
    good = fin and tb == 0 and bool(st) and (run.endswith('_r85') and ('ll4d' not in run or (esc < 0.10 and stow < 0.05)))
    print(f"{run}: finished {fin}, tracebacks {tb}, trees {st.get('trees')}, escapes {e_ok} ok / {e_f} failed ({100*esc:.1f}%), "
          f"end stow failed {st.get('end_stow_failed', 0)} ({100*stow:.1f}%) -> {'PASS' if good else 'FAIL'}")
    ok &= good
print('N0 PASS' if ok else 'N0 FAIL')
sys.exit(0 if ok else 1)
