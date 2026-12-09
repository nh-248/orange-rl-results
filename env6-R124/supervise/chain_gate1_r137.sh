#!/bin/bash
# GATE 1 -> revision 6-R137 (user decisions 2026-12-03: the stuck-arm fix at gate 1, "Yes, confirm" incl. the oracle
# re-run; "Start automatically" before the Friday review; ROBUSTNESS_PLAN "STUCK-ARM FIX AT GATE 1"). [camera] only.
# Waits for chain_cam1_r124 to finish (its last run cam_oracle_d), checks that run's health (cam_check.py), then:
#   1. applies step_away_gate1.patch (agri-ws-e1, reviewed by agri-ws-17) + r137_bump.patch (ENV_REVISION 6-R137,
#      FULL_KNOWLEDGE_SAME_AS ("6-R124",), version pins in 7 checks, check_step_away_bump.py): sha guards, dry runs,
#      ONE build, the FULL offline suite with default threads (the simulator is stopped): a failed check is retried
#      once, then run on HEAD WITHOUT the patches -- failing there too = pre-existing, logged, not blocking
#      (check_imitation / check_dqfd_finetune are thread-sensitive); any other failure -> both patches reversed +
#      rebuilt, STOP; one commit;
#   2. links the 6-R88 pose selectors into env6-R137 (EVALUATED via --policies-from 6-R88, as in 6-R124);
#   3. smokes g1_smoke_b / g1_smoke_d (--smoke, 3 trees per arm): PASS = exit 0 and no Traceback, else HOLD;
#   4. the camera pose runs in 6-R137, 60 trees 9000-9059, nearest-first only (each checked by cam_check.py; FAIL ->
#      HOLD; the ledger entries are written the next morning, the overnight auto-continue rule):
#        g1_sel_b / g1_sel_d       the full-knowledge selector (the N5 comparison base)
#          + after each: analysis/step_away_rule.py (pre-set): the step away TRIED on tree 9054 (live MoveIt contact
#            parsing), failed <= ok, and (direct) no tree outside 9054 with >= 2 failed park moves -> else HOLD
#        g1_short_b / g1_short_d   --pose-rule shortest
#        g1_rand_b / g1_rand_d     --pose-rule random
#        g1_oracle_b / g1_oracle_d --pose-rule oracle  [oracle] N9p ceiling
#   then STOP: the camera pose training (N5) waits for the user's OK at the review.
# Every 6-R137 output goes to experiment_results/env6-R137/ (its own folder; the 6-R124 camera results stay 6-R124).
R124="$HOME/agri_ws/experiment_results/env6-R124"; R88="$HOME/agri_ws/experiment_results/env6-R88"
R="$HOME/agri_ws/experiment_results/env6-R137"; D="$R/supervise"; mkdir -p "$D"
LOG="$D/chain_gate1_r137.log"; CAM1="$R124/supervise/chain_cam1_r124.log"; AN="$R124/analysis"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
REPO="$HOME/agri_ws/src/orange_rl"; PKG="$REPO/orange_rl"
INST="$HOME/agri_ws/install/orange_rl/lib/python3.10/site-packages/orange_rl"
EV="$PKG/run_hier_eval_only.py"
P1="$R124/supervise/step_away_gate1.patch"; P1_SHA="${P1_SHA:-17f2ac3b14a59ef2}"
P2="$R124/supervise/r137_bump.patch";       P2_SHA="${P2_SHA:-1647890769f50e8a}"
LL_D="$R/lowlevel_v4d_ft_lambda0.0_seed0_selected"
B=(--perception --trees 60 --policies-from 6-R88)
DD=(--direct --perception --trees 60 --low-level "$LL_D" --policies-from 6-R88)
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
stop() { say "STOP: $*"; exit 1; }
hold() { say "HOLD: $* (agri-ws-17 / the user decides)"; exit 1; }
cd "$HOME/agri_ws" || exit 1
source /opt/ros/iron/setup.bash
source install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$HOME/cyclonedds_lo.xml"
busy() { pgrep -f "^(/usr/bin/|/bin/)?bash [^ ]*scripts/supervise\.sh " > /dev/null || pgrep -x gzserver > /dev/null; }
stale() { local d=0
  for f in "$PKG"/*.py; do cmp -s "$f" "$INST/$(basename "$f")" || { say "stale install: $(basename "$f")"; d=1; }; done; return $d; }
done_ok() { grep -qE "^[0-9-]{10} [0-9:]{8} END $1: supervise exit code 0$" "$LOG" 2>/dev/null; }
launch() { local name=$1; shift
  if done_ok "$name"; then say "skip $name (already finished)"; return 0; fi
  sleep 120
  if busy; then stop "another simulator/supervisor is running before $name"; fi
  if ! stale; then stop "source differs from install before $name"; fi
  grep -q '^ENV_REVISION = "6-R137"' "$INST/env_revision.py" || stop "installed ENV_REVISION is not 6-R137 before $name"
  say "START $name: $SUP $name python3 $*"; "$SUP" "$name" python3 "$@"; local rc=$?; say "END $name: supervise exit code $rc"; return $rc; }
curves() { grep -o "curves saved to [^ ]*" "$D/$1/job.log" 2>/dev/null | tail -n 1 | cut -d' ' -f4; }
check() {   # $1 run name: the pre-set health limits (cam_check.py) on its curves -> analysis/auto_<run>.txt
  local c; c=$(curves "$1"); [ -n "$c" ] && [ -f "$c" ] || hold "$1: no curves file"
  mkdir -p "$R/analysis"
  python3 "$AN/cam_check.py" "$c" "$1" > "$R/analysis/auto_$1.txt" 2>&1 || hold "$1: $(tail -n 1 "$R/analysis/auto_$1.txt")"
  say "health limits PASS $1 (env6-R137/analysis/auto_$1.txt; ledger entry next morning)"; }
say "chain started (pid $$)"
# 0. wait for chain_cam1_r124's end (gate 1) and check its last run
if ! grep -q '^ENV_REVISION = "6-R137"' "$INST/env_revision.py"; then
  N0=$(grep -cE "STOP: |AUTO HOLD" "$CAM1")        # holds already reviewed before this chain started
  until grep -q "chain_cam1 done" "$CAM1" 2>/dev/null; do
    [ "$(grep -cE "STOP: |AUTO HOLD" "$CAM1")" -gt "$N0" ] && hold "chain_cam1_r124 stopped or held (a new STOP / AUTO HOLD line)"
    sleep 120
  done
  C=$(grep -o "curves saved to [^ ]*" "$R124/supervise/cam_oracle_d/job.log" 2>/dev/null | tail -n 1 | cut -d' ' -f4)
  [ -n "$C" ] && [ -f "$C" ] || hold "cam_oracle_d: no curves file"
  python3 "$AN/cam_check.py" "$C" cam_oracle_d > "$AN/auto_cam_oracle_d.txt" 2>&1 || hold "cam_oracle_d: $(tail -n 1 "$AN/auto_cam_oracle_d.txt")"
  say "cam_oracle_d health limits PASS (env6-R124/analysis/auto_cam_oracle_d.txt)"
  sleep 60
  busy && stop "a simulator/supervisor is still running"
  git -C "$REPO" diff --quiet HEAD -- orange_rl/ offline_checks/ || stop "uncommitted changes in orange_rl/ or offline_checks/"
  [ "$(sha256sum "$P1" | cut -c1-16)" = "$P1_SHA" ] || stop "step_away_gate1.patch checksum changed"
  [ "$(sha256sum "$P2" | cut -c1-16)" = "$P2_SHA" ] || stop "r137_bump.patch checksum changed"
  (cd "$REPO" && git apply --check "$P1" && git apply --check "$P2") >> "$LOG" 2>&1 || stop "dry run failed"
  (cd "$REPO" && git apply "$P1" && git apply "$P2") >> "$LOG" 2>&1 || stop "apply failed"
  rev() { (cd "$REPO" && git apply -R "$P2"; git apply -R "$P1"; rm -f offline_checks/check_step_away.py offline_checks/check_step_away_bump.py) >> "$LOG" 2>&1
          (cd "$HOME/agri_ws" && colcon build --packages-select orange_rl >> "$LOG" 2>&1); stop "$1 (both patches reversed, rebuilt)"; }
  (cd "$HOME/agri_ws" && colcon build --packages-select orange_rl >> "$LOG" 2>&1) || rev "colcon build failed"
  stale || rev "install differs from source"
  FAIL=0
  BASE="$D/.head_wt"; rm -rf "$BASE"; git -C "$REPO" worktree prune; git -C "$REPO" worktree add -q --detach "$BASE" HEAD   # HEAD, no patches
  for c in "$REPO"/offline_checks/check_*.py; do
    (cd "$REPO" && timeout 900 python3 "$c" > /dev/null 2>&1) && continue
    out=$(cd "$REPO" && timeout 900 python3 "$c" 2>&1) && { say "retry PASS $(basename "$c")"; continue; }
    b="$BASE/offline_checks/$(basename "$c")"
    if [ -f "$b" ] && ! (cd "$BASE" && PYTHONPATH="$BASE:$PYTHONPATH" timeout 900 python3 "$b" > /dev/null 2>&1); then
      say "PRE-EXISTING FAIL $(basename "$c") (fails on HEAD without the patches too; not blocking)"; echo "$out" | tail -n 5 >> "$LOG"; continue; fi
    FAIL=$((FAIL+1)); say "CHECK FAIL $(basename "$c")"; echo "$out" | tail -n 15 >> "$LOG"
  done
  git -C "$REPO" worktree remove --force "$BASE" >> "$LOG" 2>&1
  (cd "$REPO" && timeout 900 bash offline_checks/check_supervise.sh >> "$LOG" 2>&1) || { FAIL=$((FAIL+1)); say "CHECK FAIL check_supervise.sh"; }
  [ $FAIL -eq 0 ] || rev "$FAIL offline check(s) failed"
  FILES=$(cd "$REPO" && git apply --numstat "$P1" "$P2" 2>/dev/null | awk '{print $3}' | sort -u | tr '\n' ' ')
  git -C "$REPO" add -- $FILES && \
  git -C "$REPO" commit -q -m "Revision 6-R137 (camera only): step away from a mapped fruit (R135 stuck arm; agri-ws-e1, reviewed by agri-ws-17; user 2026-12-03)

Patches env6-R124/supervise/step_away_gate1.patch (sha256 $P1_SHA...) + r137_bump.patch (sha256 $P2_SHA...): ENV_REVISION 6-R137,
FULL_KNOWLEDGE_SAME_AS (\"6-R124\",) (check_step_away_bump: full-knowledge modules byte-identical to 6-R124), PROVISIONAL
STEP_AWAY_DISTS (0.02, 0.04, 0.06) m and STEP_AWAY_MAX_JOINT 0.35 rad. Full offline suite PASS; rebuilt.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $FILES || stop "commit failed"
  say "6-R137 applied: $(git -C "$REPO" log --oneline -1)"
fi
grep -q '^ENV_REVISION = "6-R137"' "$INST/env_revision.py" || stop "installed ENV_REVISION is not 6-R137"
# 2. the 6-R88 pose selectors, linked (stamps stay 6-R88; evaluation only)
for f in lowlevel_v4_lambda0.0_seed0_selected lowlevel_v4d_ft_lambda0.0_seed0_selected; do
  for x in .zip _meta.json; do [ -e "$R/$f$x" ] || ln -s "$R88/$f$x" "$R/$f$x"; done
done
say "6-R88 pose selectors linked into env6-R137 (evaluation only)"
# 3. smokes
for s in b d; do
  if [ $s = b ]; then A=("${B[@]}"); else A=("${DD[@]}"); fi
  launch g1_smoke_$s "$EV" "${A[@]}" --smoke --arms nearest || hold "g1_smoke_$s failed"
  grep -q "Traceback" "$D/g1_smoke_$s/job.log" && hold "g1_smoke_$s: Traceback in job.log"
  say "smoke g1_smoke_$s PASS (exit 0, no Traceback)"
done
# 4. the camera pose runs in 6-R137
launch g1_sel_b    "$EV" "${B[@]}"  --arms nearest || hold "g1_sel_b failed"; check g1_sel_b
python3 "$AN/step_away_rule.py" "$(curves g1_sel_b)" basket >> "$LOG" 2>&1 || hold "g1_sel_b: the pre-set step-away rule failed (see the log)"
say "g1_sel_b: step-away rule PASS"
launch g1_sel_d    "$EV" "${DD[@]}" --arms nearest || hold "g1_sel_d failed"; check g1_sel_d
python3 "$AN/step_away_rule.py" "$(curves g1_sel_d)" direct >> "$LOG" 2>&1 || hold "g1_sel_d: the pre-set step-away rule failed (see the log)"
say "g1_sel_d: step-away rule PASS"
launch g1_short_b  "$EV" "${B[@]}"  --pose-rule shortest --arms nearest || hold "g1_short_b failed"; check g1_short_b
launch g1_short_d  "$EV" "${DD[@]}" --pose-rule shortest --arms nearest || hold "g1_short_d failed"; check g1_short_d
launch g1_rand_b   "$EV" "${B[@]}"  --pose-rule random --arms nearest || hold "g1_rand_b failed";  check g1_rand_b
launch g1_rand_d   "$EV" "${DD[@]}" --pose-rule random --arms nearest || hold "g1_rand_d failed";  check g1_rand_d
launch g1_oracle_b "$EV" "${B[@]}"  --pose-rule oracle --arms nearest || hold "g1_oracle_b failed"; check g1_oracle_b
launch g1_oracle_d "$EV" "${DD[@]}" --pose-rule oracle --arms nearest || hold "g1_oracle_d failed"; check g1_oracle_d
say "chain_gate1_r137 done: 6-R137 camera pose runs + oracle -> STOP; the camera pose training (N5) waits for the user's OK at the review"
