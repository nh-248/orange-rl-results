#!/bin/bash
# Merge the contact-aware unit C1 (branch contact-logging, 18206b0; agri-ws-e1, reviewed by agri-ws-17) into src, then ONLY
# its smokes (user 2026-12-06: "Merge + short tests, then ask"). Commit-first, then build + suite, reset --keep rollback.
# (Derived from merge_wrist_w1.sh.) New files only; ENV_REVISION stays 6-R137; wrist results are labelled
# [wrist camera] W1 in their own *_wrist folders. Any failure before the commit -> the merge is aborted / reverted, STOP.
R="$HOME/agri_ws/experiment_results/env6-R137"; D="$R/supervise"; LOG="$D/merge_c1.log"
REPO="$HOME/agri_ws/src/orange_rl"; PKG="$REPO/orange_rl"
INST="$HOME/agri_ws/install/orange_rl/lib/python3.10/site-packages/orange_rl"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
HEAD_W="18206b0"   # C1: contact-aware class (no-ff merge)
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
  [ "$(git -C "$REPO" diff --name-status "$(git -C "$REPO" merge-base HEAD "$HEAD_W")" "$HEAD_W" | awk '{print $1}' | sort -u)" = "A" ] \
    || stop "the branch changes existing files (expected additions only)"
  git -C "$REPO" merge --no-ff --no-commit "$HEAD_W" >> "$LOG" 2>&1 || { git -C "$REPO" merge --abort; stop "merge failed"; }
  # check_legacy pins the number of orange_rl modules: the merge adds 3 (test-only pin; allowed at the merge by
  # wrist_branch_history.ALLOWED_AT_MERGE). Staged, so a merge --abort reverts it too.
  python3 - "$REPO/offline_checks/check_legacy.py" <<'PY' || { git -C "$REPO" merge --abort; stop "check_legacy count edit failed"; }
import sys
p = sys.argv[1]; s = open(p).read()
o = "len(legacy) == 35 and len(current) == 39)"
n = "len(legacy) == 35 and len(current) == 42)"
assert s.count(o) == 1
s = s.replace(o, n).replace("run_wrist_eval.py; 2026-12-06)", "run_wrist_eval.py; 2026-12-06); 42 since the C1 merge (contact_aware.py, run_contact_eval.py, train_pose_selector_contact.py; 2026-12-06)")
open(p, "w").write(s)
PY
  git -C "$REPO" add offline_checks/check_legacy.py
  git -C "$REPO" commit -q -m "Merge branch contact-logging (C1, $HEAD_W): the contact-aware objective class, new files only (agri-ws-e1, reviewed by agri-ws-17; user 2026-12-06)

ClusterFullTreeContactEnv(ContactAwareMixin, ClusterFullTreePerceptionEnv), OBJECTIVE_REVISION C1, frozen weights firm 0.30 /
wood 0.125 / brush 0.025; runner run_contact_eval.py, trainer train_pose_selector_contact.py. The camera env and shared files
untouched; ENV_REVISION stays 6-R137. check_legacy count 39 -> 42 (test-only pin). Committed BEFORE the offline suite; rolled back on failure.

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
# smokes only (the contact-aware training waits for the user's go)
EVC="$PKG/run_contact_eval.py"; TRC="$PKG/train_pose_selector_contact.py"; LLD="$R/lowlevel_v4d_ft_lambda0.0_seed0_selected"
run_smoke() { local name=$1; shift
  grep -qE "END $name: supervise exit code 0" "$LOG" && { say "skip $name"; return 0; }
  sleep 60
  say "START $name: $SUP $name python3 $*"; "$SUP" "$name" python3 "$@"; local rc=$?; say "END $name: supervise exit code $rc"
  [ $rc -eq 0 ] || stop "$name failed"
  grep -q Traceback "$D/$name/job.log" && stop "$name: Traceback"; return 0; }
run_smoke smoke_c1_b  "$EVC" --perception --smoke --arms nearest --pose-rule shortest --policies-from 6-R88
run_smoke smoke_c1_d  "$EVC" --perception --direct --smoke --arms nearest --pose-rule shortest --low-level "$LLD" --policies-from 6-R88
run_smoke smoke_c1_tr "$TRC" --smoke --seeds 0
say "C1 smokes done: report contact_cost / objective_revision / motion_log / carry tags; the contact-aware training waits for the user's go"
