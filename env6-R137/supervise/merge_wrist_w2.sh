#!/bin/bash
# POST-CHAIN QUEUE step 2 (user 2026-12-09: "you have the permission for all this"; W2 confirmed 2026-12-07 "go ahead").
# Merge branch wrist-contact at tip 1db9ea7 (wrist + C1 + W2; agri-ws-e1, reviewed by agri-ws-17: new files only) into
# src, plus in the SAME merge commit:
#   - check_legacy.py: module count 42 -> 45 (the three new modules);
#   - the maintainer name / email -> nh-248 (package.xml, setup.py; agri-ws-54 relay, confirmed by the user 2026-12-09).
# Commit-first, then build + the full offline suite; any failure -> reset --keep rollback + rebuild, STOP.
# Then ONLY the smokes (smoke_wc2_b / _d, [wrist camera] W2 + C1, shortest poses); the full wrist runs wait for the user.
# ENV_REVISION stays 6-R137 (new files only); wrist results carry META wrist_revision W2 in their own *_wrist_contact folders.
# (Derived from merge_ml2.sh.)
R="$HOME/agri_ws/experiment_results/env6-R137"; D="$R/supervise"; LOG="$D/merge_wrist_w2.log"
REPO="$HOME/agri_ws/src/orange_rl"; PKG="$REPO/orange_rl"
INST="$HOME/agri_ws/install/orange_rl/lib/python3.10/site-packages/orange_rl"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
HEAD_W="1db9ea7"
ALLOWED="offline_checks/check_wrist_contact.py orange_rl/run_wrist_contact_eval.py orange_rl/wrist_contact_env.py orange_rl/wrist_env_w2.py "
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
stop() { say "STOP: $*"; exit 1; }
cd "$HOME/agri_ws" || exit 1
source /opt/ros/iron/setup.bash; source install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$HOME/cyclonedds_lo.xml"
pgrep -x gzserver > /dev/null && stop "a simulator is running"
pgrep -f "^(/usr/bin/|/bin/)?bash [^ ]*chain_[a-z0-9_]+\.sh" > /dev/null && stop "a chain is running"
git -C "$REPO" diff --quiet HEAD -- orange_rl/ offline_checks/ config/ urdf/ package.xml setup.py || stop "uncommitted changes"
PRE=$(git -C "$REPO" rev-parse HEAD)
if ! git -C "$REPO" merge-base --is-ancestor "$HEAD_W" HEAD; then
  [ "$(git -C "$REPO" diff --name-only "$(git -C "$REPO" merge-base HEAD "$HEAD_W")" "$HEAD_W" | sort | tr '\n' ' ')" = "$ALLOWED" ] \
    || stop "the branch touches more than its four new files"
  git -C "$REPO" merge --no-ff --no-commit "$HEAD_W" >> "$LOG" 2>&1 || { git -C "$REPO" merge --abort; stop "merge failed"; }
  # the module count (42 -> 45) and the maintainer fields, in the merge commit
  python3 - "$REPO" >> "$LOG" 2>&1 <<'PY' || { git -C "$REPO" merge --abort; stop "count / maintainer edit failed"; }
import sys
r = sys.argv[1]
def sub(p, a, b):
    s = open(f'{r}/{p}').read(); assert s.count(a) == 1, (p, a); open(f'{r}/{p}', 'w').write(s.replace(a, b)); print('edited', p)
sub('offline_checks/check_legacy.py', 'len(legacy) == 35 and len(current) == 42)', 'len(legacy) == 35 and len(current) == 45)')
s = open(f'{r}/offline_checks/check_legacy.py').read().splitlines()
i = next(k for k, l in enumerate(s) if 'len(current) == 45)' in l)
s[i] += ('; 45 since the wrist + C1 + W2 merge (run_wrist_contact_eval.py, wrist_contact_env.py, wrist_env_w2.py; '
         '2026-12-11)')
open(f'{r}/offline_checks/check_legacy.py', 'w').write('\n'.join(s) + '\n')
sub('package.xml', '<maintainer email="abdallah.ibn.hesham98@gmail.com">eue</maintainer>',
    '<maintainer email="nh-248@users.noreply.github.com">nh-248</maintainer>')
sub('setup.py', "maintainer='eue',", "maintainer='nh-248',")
sub('setup.py', "maintainer_email='abdallah.ibn.hesham98@gmail.com',", "maintainer_email='nh-248@users.noreply.github.com',")
PY
  git -C "$REPO" add offline_checks/check_legacy.py package.xml setup.py
  git -C "$REPO" commit -q -m "Merge branch wrist-contact ($HEAD_W): [wrist camera] + C1 + W2 (looks along the approach), new files only (agri-ws-e1, reviewed by agri-ws-17; user 2026-12-07 / 2026-12-09)

Adds wrist_env_w2.py (W2: wrist looks along the executed approach after the attempt's checks, up to t_stop; no step-away
from them; none on a failed approach or the simulated reverse), wrist_contact_env.py (the wrist class under the C1
objective, WRIST_REVISION W2), run_wrist_contact_eval.py (separate runner) and check_wrist_contact.py. No existing file's
behaviour changes; ENV_REVISION stays 6-R137. Also in this commit: check_legacy module count 42 -> 45; package maintainer
name / email -> nh-248 (user 2026-12-09). Committed before the suite.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" || { git -C "$REPO" merge --abort; stop "commit failed"; }
  say "merge committed (suite next): $(git -C "$REPO" log --oneline -1)"
  undo() { git -C "$REPO" reset --keep "$PRE" >> "$LOG" 2>&1; (cd "$HOME/agri_ws" && colcon build --packages-select orange_rl >> "$LOG" 2>&1)
           stop "$1 (merge commit rolled back with reset --keep to $PRE, rebuilt)"; }
  (cd "$HOME/agri_ws" && colcon build --packages-select orange_rl >> "$LOG" 2>&1) || undo "colcon build failed"
  for f in "$PKG"/*.py; do cmp -s "$f" "$INST/$(basename "$f")" || undo "install differs: $(basename "$f")"; done
  BASE="$D/.head_wt_w2"; rm -rf "$BASE"; git -C "$REPO" worktree prune; git -C "$REPO" worktree add -q --detach "$BASE" "$PRE"
  FAIL=0
  for c in "$REPO"/offline_checks/check_*.py; do
    (cd "$REPO" && timeout 900 python3 "$c" > /dev/null 2>&1) && continue
    out=$(cd "$REPO" && timeout 900 python3 "$c" 2>&1) && { say "retry PASS $(basename "$c")"; continue; }
    b="$BASE/offline_checks/$(basename "$c")"
    if [ -f "$b" ] && ! grep -q "/home/eue/agri_ws/src" "$c" && \
       ! (cd "$BASE" && PYTHONPATH="$BASE:$PYTHONPATH" timeout 900 python3 "$b" > /dev/null 2>&1); then
      say "PRE-EXISTING FAIL $(basename "$c") (fails on the pre-merge HEAD too; no hard-coded src path)"; echo "$out" | tail -n 5 >> "$LOG"; continue; fi
    FAIL=$((FAIL+1)); say "CHECK FAIL $(basename "$c")"; { echo "$out" | grep -E "^FAIL|Error|Traceback" | head -n 10; echo "$out" | tail -n 5; } >> "$LOG"
  done
  git -C "$REPO" worktree remove --force "$BASE" >> "$LOG" 2>&1
  (cd "$REPO" && timeout 900 bash offline_checks/check_supervise.sh >> "$LOG" 2>&1) || { FAIL=$((FAIL+1)); say "CHECK FAIL check_supervise.sh"; }
  [ $FAIL -eq 0 ] || undo "$FAIL offline check(s) failed"
  say "merged and suite PASS: $(git -C "$REPO" log --oneline -1)"
fi
# smokes only (the full wrist runs wait for the user's go)
EVW="$PKG/run_wrist_contact_eval.py"; LLD="$R/lowlevel_v4d_ft_lambda0.0_seed0_selected"
for s in b d; do
  name=smoke_wc2_$s
  grep -qE "END $name: supervise exit code 0" "$LOG" && { say "skip $name"; continue; }
  sleep 60
  if [ $s = b ]; then A=(--perception --smoke --arms nearest --pose-rule shortest --policies-from 6-R88)
  else A=(--perception --direct --smoke --arms nearest --pose-rule shortest --low-level "$LLD" --policies-from 6-R88); fi
  say "START $name: $SUP $name python3 $EVW ${A[*]}"; "$SUP" "$name" python3 "$EVW" "${A[@]}"; rc=$?; say "END $name: supervise exit code $rc"
  [ $rc -eq 0 ] || stop "$name failed"
  grep -q Traceback "$D/$name/job.log" && stop "$name: Traceback"
  C=$(grep -o "curves saved to [^ ]*" "$D/$name/job.log" | tail -n 1 | cut -d' ' -f4)
  python3 - "$C" >> "$LOG" 2>&1 <<'PY' || stop "$name: W2 / C1 META or counter check failed (see the log)"
import json, sys
D = json.load(open(sys.argv[1])); m = D['meta']
wr = (m.get('wrist_camera') or {}).get('wrist_revision'); ob = m.get('objective') or {}
print(f"{sys.argv[1]}\n  META env {m.get('env_revision')} wrist_revision {wr} objective {ob.get('objective_revision')} "
      f"motion_log_version {ob.get('motion_log_version')} pose_rule {m.get('pose_rule')}")
assert m.get('env_revision') == '6-R137' and wr == 'W2' and ob.get('objective_revision') == 'C1'
assert int(ob.get('motion_log_version', 1)) >= 2
tot = {}
for e in D['curves']['nearest']:
    p = e['percept']
    keys = ('wrist_looks', 'wrist_move_looks', 'wrist_approach_looks', 'wrist_map_changes', 'wrist_step_aways')
    print(f"  tree {e['seed']}: picks {e['outcomes']['picked']}, " + ', '.join(f"{k} {p.get(k)}" for k in keys)
          + f", contact_cost {p.get('contact_cost')}")
    for k in keys:
        tot[k] = tot.get(k, 0) + (p.get(k) or 0)
print('  totals', tot)
assert tot.get('wrist_approach_looks', 0) > 0, 'W2 took no looks along the approach'
print('  W2 SMOKE CHECK: PASS')
PY
  say "$name: META (6-R137, W2, C1, motion log v2) + approach looks PASS"
done
say "wrist W2 smokes done; the full wrist runs wait for the user's go"
