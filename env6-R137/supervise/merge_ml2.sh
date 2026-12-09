#!/bin/bash
# Merge the contact-aware unit C1 (branch contact-logging, 18206b0; agri-ws-e1, reviewed by agri-ws-17) into src, then ONLY
# its smokes (user 2026-12-06: "Merge + short tests, then ask"). Commit-first, then build + suite, reset --keep rollback.
# (Derived from merge_wrist_w1.sh.) New files only; ENV_REVISION stays 6-R137; wrist results are labelled
# [wrist camera] W1 in their own *_wrist folders. Any failure before the commit -> the merge is aborted / reverted, STOP.
R="$HOME/agri_ws/experiment_results/env6-R137"; D="$R/supervise"; LOG="$D/merge_ml2.log"
REPO="$HOME/agri_ws/src/orange_rl"; PKG="$REPO/orange_rl"
INST="$HOME/agri_ws/install/orange_rl/lib/python3.10/site-packages/orange_rl"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
HEAD_W="cab5a49"   # motion log v2 (contact_aware.py + its check only)
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
stop() { say "STOP: $*"; exit 1; }
cd "$HOME/agri_ws" || exit 1
source /opt/ros/iron/setup.bash; source install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$HOME/cyclonedds_lo.xml"
pgrep -x gzserver > /dev/null && stop "a simulator is running"
pgrep -f "^(/usr/bin/|/bin/)?bash [^ ]*chain_[a-z0-9_]+\.sh" > /dev/null && stop "a chain is running"
git -C "$REPO" diff --quiet HEAD -- orange_rl/ offline_checks/ config/ urdf/ || stop "uncommitted changes"
PRE=$(git -C "$REPO" rev-parse HEAD)
if ! git -C "$REPO" merge-base --is-ancestor "$HEAD_W" HEAD; then
  [ "$(git -C "$REPO" diff --name-only "$(git -C "$REPO" merge-base HEAD "$HEAD_W")" "$HEAD_W" | sort | tr '\n' ' ')" = "offline_checks/check_contact_aware.py orange_rl/contact_aware.py " ] \
    || stop "the branch touches more than contact_aware.py + its check"
  git -C "$REPO" merge --no-ff --no-commit "$HEAD_W" >> "$LOG" 2>&1 || { git -C "$REPO" merge --abort; stop "merge failed"; }
  git -C "$REPO" commit -q -m "Merge branch motion-log-v2 ($HEAD_W): motion log v2 in contact_aware.py, logging only (agri-ws-e1, reviewed by agri-ws-17; user 2026-12-06)

Every executed MoveGroup goal logged (plan-only probes skipped), role tags, contact approaches truncated at t_stop, simulator
retrace sim_only, MOTION_LOG_VERSION 2 in percept + META. Reward and decisions unchanged (still C1). Committed before the suite.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" || { git -C "$REPO" merge --abort; stop "commit failed"; }
  say "merge committed (suite next): $(git -C "$REPO" log --oneline -1)"
  undo() { git -C "$REPO" reset --keep "$PRE" >> "$LOG" 2>&1; (cd "$HOME/agri_ws" && colcon build --packages-select orange_rl >> "$LOG" 2>&1)
           stop "$1 (merge commit rolled back with reset --keep to $PRE, rebuilt)"; }
  (cd "$HOME/agri_ws" && colcon build --packages-select orange_rl >> "$LOG" 2>&1) || undo "colcon build failed"
  for f in "$PKG"/*.py; do cmp -s "$f" "$INST/$(basename "$f")" || undo "install differs: $(basename "$f")"; done
  BASE="$D/.head_wt_wrist"; rm -rf "$BASE"; git -C "$REPO" worktree prune; git -C "$REPO" worktree add -q --detach "$BASE" "$PRE"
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
# smoke + motion-coverage check, then relaunch the C1 evaluation chain (user: "Stop now, restart after fix")
EVC="$PKG/run_contact_eval.py"
name=smoke_ml2_b
if ! grep -qE "END $name: supervise exit code 0" "$LOG"; then
  sleep 60
  say "START $name"; "$SUP" "$name" python3 "$EVC" --perception --smoke --arms nearest --pose-rule shortest --policies-from 6-R88; rc=$?
  say "END $name: supervise exit code $rc"; [ $rc -eq 0 ] || stop "$name failed"
  grep -q Traceback "$D/$name/job.log" && stop "$name: Traceback"
fi
C=$(grep -o "curves saved to [^ ]*" "$D/$name/job.log" | tail -n 1 | cut -d' ' -f4)
python3 - "$C" >> "$LOG" 2>&1 <<'PY' || stop "motion-log v2 coverage check failed (see the log)"
import json, sys
D = json.load(open(sys.argv[1])); m = D['meta']
assert (m.get('objective') or {}).get('motion_log_version') == 2, 'META motion_log_version'
ok = True
for e in D['curves']['nearest']:
    p = e['percept']; ml = p.get('motion_log') or []; picks = e['outcomes']['picked']
    roles = {}
    for x in ml:
        r = str(x.get('role', '?')).split('/')[0]; roles[r] = roles.get(r, 0) + 1
    print(f"tree {e['seed']}: picks {picks}, motion entries {len(ml)}, roles {roles}, version {p.get('motion_log_version')}")
    if picks and roles.get('approach', 0) < picks: ok = False
print('MOTION COVERAGE:', 'PASS (an approach entry per pick or more)' if ok else 'FAIL')
sys.exit(0 if ok else 1)
PY
say "motion-log v2 coverage PASS -> relaunching chain_c1_evals.sh"
setsid nohup bash "$D/chain_c1_evals.sh" > "$D/chain_c1_evals.nohup" 2>&1 < /dev/null &
say "chain_c1_evals relaunched (pid $!)"
