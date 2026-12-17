#!/bin/bash
# chain_o3: the LAST runs before the user's ~3-week leave (user 2026-12-15: "a + b + c"; every run must END by
# 11:00 Wed 16 Dec). Fruit to fruit [direct], [camera], 6-R137, C1; the C1 selector (lowlevel_v4dpt_contact_lambda0.0
# _seed0_final) supplies the live forecast (K replays). agri-ws-17; branch order-v3 reviewed + approved by agri-ws-54.
#   0. waits for "chain_o2 done" (a chain_o2 HOLD/STOP -> HOLD here: the user decides)
#   1. merges order-v3 (forecast-greedy arm, opt-in; the shortest ablation's cap fallback): commit-first, build, full
#      suite, reset --keep rollback on failure (as merge_order_v2.sh)
#   2. PRE-FLIGHT SMOKES (standard since 2026-12-15), the exact flags of each long command + --smoke (3 trees, own
#      _smoke folders), each a hard gate: smoke_fg_d (fgreedy), smoke_vs_d (shortest executing the learner: META
#      pose_rule shortest + cap 312 checked), smoke_fcfx_d (F-CF on the extra trees: seeds >= 9400 checked)
#   3. hand-off: waits for $D/o1_rulea_logged_d (R152 in the ledger) until 18:00 Tue 15 Dec; after that it continues
#      under the 2026-12-02 exception (fixed-setting evaluations, pre-set health limits; ledger the next morning)
#   4. (a) o1_fgreedy_d + o1_fgreedy_d_x (--arms fgreedy) -> health -> FROZEN c1_fgreedy_read.py d
#      (b) o1_valshort_d + o1_valshort_d_x (--snapshots-only: s0@<selection> alone, not best / END; agri-ws-54 2026-12-15): the selected order learner with --pose-rule shortest
#          EXECUTING (it still reads the selector's live forecast: an execution swap, not "trained with shortest")
#      (c) o1_fcf_d1x_d: F-CF decision 1 on the new trees 9400-9459 (repeat-every 2) -> run_fcf_eval.py --score
#      (d) the 2x2 cell nearest-first order x SHORTEST poses (user 2026-12-15 "Yes, add (d) last"): o1_nearshort_d_x
#          (9400-9459, the missing block) then o1_nearshort_d (9000-9059, identical settings for all four cells);
#          o1_cal's flags with the pose rule swapped; smoke smoke_ns_d; lowest priority, guarded like the rest
#   DEADLINE (agri-ws-54 note 4): before each job, SKIPPED if now + 1.3 x its expected duration passes 10:55 Wed 16 Dec
#   (priority order a > b > c, so c goes first); every job also runs under `timeout` to 10:55, then the simulator and
#   the job are killed (partial files resume later). At the end watch.conf is emptied: nothing relaunches on leave.
R="$HOME/agri_ws/experiment_results/env6-R137"; D="$R/supervise"; A="$R/analysis"; AN6="$HOME/agri_ws/experiment_results/env6-R124/analysis"
LOG="$D/chain_o3.log"; PREV="$D/chain_o2.log"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
REPO="$HOME/agri_ws/src/orange_rl"; PKG="$REPO/orange_rl"
INST="$HOME/agri_ws/install/orange_rl/lib/python3.10/site-packages/orange_rl"
EVO="$PKG/run_order_contact_eval.py"; FCF="$PKG/run_fcf_eval.py"
LL="$R/lowlevel_v4dpt_contact_lambda0.0_seed0_final"; CY=(--perception --direct)
BR="order-v3"; ALLOWED="offline_checks/check_order_c1.py orange_rl/run_hier_eval_only.py orange_rl/run_order_contact_eval.py "
P="hier_v9ifdpt_cnt_fclive_k3_plsel_contact"
DEADLINE=$(date -d "2026-12-16 10:55" +%s); HANDOFF_UNTIL=$(date -d "2026-12-15 18:00" +%s)
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
unwatch() { echo "CHAIN=" > "$D/watch.conf"; }
stop() { say "STOP: $*"; unwatch; exit 1; }
hold() { say "HOLD: $* (agri-ws-17 / the user decides)"; unwatch; exit 1; }
cd "$HOME/agri_ws" || exit 1
source /opt/ros/iron/setup.bash; source install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$HOME/cyclonedds_lo.xml"
busy() { pgrep -f "^(/usr/bin/|/bin/)?bash [^ ]*scripts/supervise\.sh " > /dev/null || pgrep -x gzserver > /dev/null; }
stale() { local d=0
  for f in "$PKG"/*.py; do cmp -s "$f" "$INST/$(basename "$f")" || { say "stale install: $(basename "$f")"; d=1; }; done; return $d; }
done_ok() { grep -qE "^[0-9-]{10} [0-9:]{8} END $1: supervise exit code 0$" "$LOG" 2>/dev/null; }
dur() { local s e; s=$(grep -E "START $1: " "$LOG" | tail -n 1 | cut -c1-19); e=$(grep -E "END $1: supervise exit code 0$" "$LOG" | tail -n 1 | cut -c1-19)
  [ -n "$s" ] && [ -n "$e" ] && echo $(( ($(date -d "$e" +%s) - $(date -d "$s" +%s)) / 60 )); }
# launch <name> <expected minutes> <args...>: 0 = finished, 1 = failed, 2 = SKIPPED (deadline)
launch() { local name=$1 est=$2; shift 2
  if done_ok "$name"; then say "skip $name (already finished)"; return 0; fi
  est=${est:-170}; local now; now=$(date +%s)
  if [ $(( now + est * 60 * 13 / 10 )) -gt "$DEADLINE" ]; then
    say "SKIPPED $name: now + 1.3 x ${est} min passes the 10:55 Wed 16 Dec deadline (user on leave)"; return 2; fi
  sleep 120
  if busy; then stop "another simulator/supervisor is running before $name"; fi
  if ! stale; then stop "source differs from install before $name"; fi
  grep -q '^ENV_REVISION = "6-R137"' "$INST/env_revision.py" || stop "installed ENV_REVISION is not 6-R137"
  grep -q '^OBJECTIVE_REVISION = "C1"' "$INST/contact_aware.py" || stop "installed OBJECTIVE_REVISION is not C1"
  local rem=$(( DEADLINE - $(date +%s) ))
  say "START $name: $SUP $name python3 $*"
  timeout -s TERM --kill-after=120 "$rem" "$SUP" "$name" python3 "$@"; local rc=$?
  if [ $rc -eq 124 ] || [ $rc -eq 137 ]; then
    pkill -f "orange_rl/(run_order_contact_eval|run_fcf_eval)\.py" ; sleep 5
    pkill -9 -f gzserver; pkill -9 -f gzclient; pkill -9 -f move_group; pkill -9 -f rviz2          # supervise.sh kill_sim's list
    pkill -9 -f "ros2 launch orange_rl ur5e_gazebo"; pkill -9 -f "ros2 launch ur_moveit_config"
    pkill -9 -f robot_state_publisher; pkill -9 -f "ros2_control_node|spawner"
    say "END $name: KILLED at the 10:55 deadline (partial file kept; resumes later)"; return 2; fi
  say "END $name: supervise exit code $rc"; return $rc; }
curves() { grep -o "curves saved to [^ ]*" "$D/$1/job.log" 2>/dev/null | tail -n 1 | cut -d' ' -f4; }
check() { local c; c=$(curves "$1"); [ -n "$c" ] && [ -f "$c" ] || hold "$1: no curves file"
  case "$c" in *_contact/*) ;; *) hold "$1: curves not in a *_contact folder";; esac
  python3 "$AN6/cam_check.py" "$c" "$1" > "$A/auto_$1.txt" 2>&1 || hold "$1: $(tail -n 1 "$A/auto_$1.txt")"
  say "health limits PASS $1 (env6-R137/analysis/auto_$1.txt)"; }
short_ok() { local c; c=$(curves "$1"); python3 -c "
import json,sys; m=json.load(open('$c'))['meta']
sys.exit(0 if m.get('pose_rule') == 'shortest' and int(m['order_c1'].get('time_cap_s', 0)) == 312 else 1)" \
  || hold "$1: META is not pose_rule shortest with the 312 s cap"; say "$1: META pose_rule shortest, cap 312 s"; }
fcf_file() { grep -o "F-CF saved to [^ ]*" "$D/$1/job.log" | tail -n 1 | cut -d' ' -f4; }
sha_ok() { (cd "$A" && sha256sum -c --quiet "$D/frozen_v2.sha256") || stop "a reading script differs from its frozen version"; }
K=$(python3 -c "import json; print(json.load(open('$A/c1_ik_K_d.json'))['K'])")
say "chain started (pid $$); K = $K; waiting for chain_o2 done"
# 0. wait for chain_o2
until grep -q "chain_o2 done" "$PREV" 2>/dev/null; do
  tail -n 1 "$PREV" | grep -qE "HOLD: |STOP: " && ! pgrep -f "bash chain_o2.sh" > /dev/null && hold "chain_o2 ended with: $(tail -n 1 "$PREV")"
  [ "$(date +%s)" -ge "$DEADLINE" ] && hold "chain_o2 not done by the 10:55 Wed deadline"
  sleep 120
done
echo "CHAIN=chain_o3.sh" > "$D/watch.conf"; say "chain_o2 done; watch.conf -> chain_o3.sh"
# 1. merge order-v3
if ! grep -q "order-v3 merged and suite PASS" "$LOG"; then
  pgrep -x gzserver > /dev/null && stop "a simulator is running"
  git -C "$REPO" diff --quiet HEAD -- orange_rl/ offline_checks/ config/ urdf/ package.xml setup.py || stop "uncommitted changes"
  HEAD_W=$(git -C "$REPO" rev-parse "$BR"); PRE=$(git -C "$REPO" rev-parse HEAD)
  if ! git -C "$REPO" merge-base --is-ancestor "$HEAD_W" HEAD; then
    [ "$(git -C "$REPO" diff --name-only "$(git -C "$REPO" merge-base HEAD "$HEAD_W")" "$HEAD_W" | sort | tr '\n' ' ')" = "$ALLOWED" ] \
      || stop "the branch touches files outside the reviewed list"
    git -C "$REPO" merge --no-ff --no-commit "$HEAD_W" >> "$LOG" 2>&1 || { git -C "$REPO" merge --abort; stop "merge failed"; }
    git -C "$REPO" commit -q -m "Merge branch order-v3 ($(git -C "$REPO" rev-parse --short "$HEAD_W")): forecast-greedy arm (opt-in --arms fgreedy) + the shortest ablation's cap fallback (agri-ws-17, reviewed by agri-ws-54; user 2026-12-15: tonight's runs a + b + c)

The shared evaluator gains lines only (run_hier_eval_only.py: 15 added, 0 removed); existing arm lists unchanged.
Committed before the suite.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" || { git -C "$REPO" merge --abort; stop "commit failed"; }
    say "merge committed (suite next): $(git -C "$REPO" log --oneline -1)"
    undo() { git -C "$REPO" reset --keep "$PRE" >> "$LOG" 2>&1; (cd "$HOME/agri_ws" && colcon build --packages-select orange_rl >> "$LOG" 2>&1)
             stop "$1 (merge commit rolled back with reset --keep to $PRE, rebuilt)"; }
    (cd "$HOME/agri_ws" && colcon build --packages-select orange_rl >> "$LOG" 2>&1) || undo "colcon build failed"
    for f in "$PKG"/*.py; do cmp -s "$f" "$INST/$(basename "$f")" || undo "install differs: $(basename "$f")"; done
    BASE="$D/.head_wt_v3"; rm -rf "$BASE"; git -C "$REPO" worktree prune; git -C "$REPO" worktree add -q --detach "$BASE" "$PRE"
    FAIL=0
    for c in "$REPO"/offline_checks/check_*.py; do
      (cd "$REPO" && timeout 1500 python3 "$c" > /dev/null 2>&1) && continue
      out=$(cd "$REPO" && timeout 1500 python3 "$c" 2>&1) && { say "retry PASS $(basename "$c")"; continue; }
      b="$BASE/offline_checks/$(basename "$c")"
      if [ -f "$b" ] && ! grep -q "/home/eue/agri_ws/src" "$c" && \
         ! (cd "$BASE" && PYTHONPATH="$BASE:$PYTHONPATH" timeout 1500 python3 "$b" > /dev/null 2>&1); then
        say "PRE-EXISTING FAIL $(basename "$c") (fails on the pre-merge HEAD too; no hard-coded src path)"; echo "$out" | tail -n 5 >> "$LOG"; continue; fi
      FAIL=$((FAIL+1)); say "CHECK FAIL $(basename "$c")"; { echo "$out" | grep -E "^FAIL|Error|Traceback" | head -n 10; echo "$out" | tail -n 5; } >> "$LOG"
    done
    git -C "$REPO" worktree remove --force "$BASE" >> "$LOG" 2>&1
    (cd "$REPO" && timeout 900 bash offline_checks/check_supervise.sh >> "$LOG" 2>&1) || { FAIL=$((FAIL+1)); say "CHECK FAIL check_supervise.sh"; }
    [ $FAIL -eq 0 ] || undo "$FAIL offline check(s) failed"
  fi
  say "order-v3 merged and suite PASS: $(git -C "$REPO" log --oneline -1)"
fi
git -C "$REPO" diff --quiet HEAD -- orange_rl/ offline_checks/ || stop "uncommitted changes in orange_rl/ or offline_checks/"
grep -q "def _forecast_greedy" "$INST/run_hier_eval_only.py" || stop "installed package has no fgreedy arm"
sha_ok
ST=$(python3 -c "import json; print(json.load(open('$A/c1_order_selection_d.json'))['selected_step'])")
[ "$ST" = 4000 ] || hold "selection json gives s0@$ST, not the s0@4000 of R151/R152"
# 2. pre-flight smokes (exact flags + --smoke; the _x variants carry every flag of both blocks)
launch smoke_fg_d 30 "$EVO" "${CY[@]}" --low-level "$LL" --forecast live --forecast-k "$K" --trees 60 --arms fgreedy \
  --extra-trees --smoke || hold "smoke_fg_d failed"
c=$(curves smoke_fg_d); python3 -c "import json,sys; d=json.load(open('$c')); sys.exit(0 if set(d['curves'])=={'fgreedy'} else 1)" \
  || hold "smoke_fg_d: curves are not the fgreedy arm only"
launch smoke_vs_d 40 "$EVO" "${CY[@]}" --pose-rule shortest --low-level "$LL" --forecast live --forecast-k "$K" --trees 60 \
  --arms learned --models "$P" --seeds 0 --snapshots --snapshot-steps "$ST" --snapshots-only --extra-trees --smoke || hold "smoke_vs_d failed"
short_ok smoke_vs_d
c=$(curves smoke_vs_d); python3 -c "import json,sys; d=json.load(open('$c')); sys.exit(0 if set(d['curves'])=={'s0@$ST'} else 1)" \
  || hold "smoke_vs_d: curves are not s0@$ST only (--snapshots-only)"
launch smoke_fcfx_d 40 "$FCF" "${CY[@]}" --low-level "$LL" --forecast live --forecast-k "$K" --trees 60 --at-decision 1 \
  --repeat-every 2 --extra-trees --smoke || hold "smoke_fcfx_d failed"
F=$(fcf_file smoke_fcfx_d); python3 -c "import json,sys; d=json.load(open('$F')); s=[t['seed'] for t in d['trees']]; sys.exit(0 if s and min(s)>=9400 else 1)" \
  || hold "smoke_fcfx_d: F-CF trees are not from 9400 on"
launch smoke_ns_d 30 "$EVO" "${CY[@]}" --pose-rule shortest --low-level "$LL" --forecast live --forecast-k "$K" --trees 60 \
  --arms nearest --extra-trees --smoke || hold "smoke_ns_d failed"
c=$(curves smoke_ns_d); python3 -c "import json,sys; d=json.load(open('$c')); sys.exit(0 if set(d['curves'])=={'nearest'} and d['meta'].get('pose_rule')=='shortest' else 1)" \
  || hold "smoke_ns_d: not the nearest arm alone with pose_rule shortest"
say "pre-flight smokes PASS (fgreedy, shortest executing, F-CF extra trees, nearest x shortest)"
# 3. hand-off (R152)
until [ -f "$D/o1_rulea_logged_d" ]; do
  if [ "$(date +%s)" -ge "$HANDOFF_UNTIL" ]; then
    say "hand-off: R152 not marked by 18:00; continuing under the 2026-12-02 exception (fixed-setting evaluations, pre-set health limits; ledger next morning)"; break; fi
  sleep 120
done
# 4a. forecast-greedy
launch o1_fgreedy_d 85 "$EVO" "${CY[@]}" --low-level "$LL" --forecast live --forecast-k "$K" --trees 60 --arms fgreedy; rc=$?
[ $rc -eq 1 ] && hold "o1_fgreedy_d failed"; [ $rc -eq 0 ] && check o1_fgreedy_d
if [ $rc -eq 0 ]; then
  launch o1_fgreedy_d_x "$(dur o1_fgreedy_d)" "$EVO" "${CY[@]}" --low-level "$LL" --forecast live --forecast-k "$K" --trees 60 \
    --arms fgreedy --extra-trees; rc=$?
  [ $rc -eq 1 ] && hold "o1_fgreedy_d_x failed"
  if [ $rc -eq 0 ]; then check o1_fgreedy_d_x; sha_ok
    python3 "$A/c1_fgreedy_read.py" d > "$A/c1_fgreedy_reading_d.txt" 2>&1 || say "fgreedy reading crashed (see analysis/c1_fgreedy_reading_d.txt)"
    say "fgreedy read: env6-R137/analysis/c1_fgreedy_reading_d.txt"; fi
fi
# 4b. shortest executing the learner (evaluation-only ablation)
launch o1_valshort_d 80 "$EVO" "${CY[@]}" --pose-rule shortest --low-level "$LL" --forecast live --forecast-k "$K" --trees 60 \
  --arms learned --models "$P" --seeds 0 --snapshots --snapshot-steps "$ST" --snapshots-only; rc=$?
[ $rc -eq 1 ] && hold "o1_valshort_d failed"; [ $rc -eq 0 ] && { check o1_valshort_d; short_ok o1_valshort_d; }
if [ $rc -eq 0 ]; then
  launch o1_valshort_d_x "$(dur o1_valshort_d)" "$EVO" "${CY[@]}" --pose-rule shortest --low-level "$LL" --forecast live \
    --forecast-k "$K" --trees 60 --arms learned --models "$P" --seeds 0 --snapshots --snapshot-steps "$ST" --snapshots-only --extra-trees; rc=$?
  [ $rc -eq 1 ] && hold "o1_valshort_d_x failed"; [ $rc -eq 0 ] && { check o1_valshort_d_x; short_ok o1_valshort_d_x; }
fi
# 4c. F-CF on the new trees
launch o1_fcf_d1x_d 305 "$FCF" "${CY[@]}" --low-level "$LL" --forecast live --forecast-k "$K" --trees 60 --at-decision 1 \
  --repeat-every 2 --extra-trees; rc=$?
[ $rc -eq 1 ] && hold "o1_fcf_d1x_d failed"
if [ $rc -eq 0 ]; then F=$(fcf_file o1_fcf_d1x_d)
  python3 "$FCF" --score "$F" > "$A/c1_fcf_score_d1x_d.txt" 2>&1 || say "F-CF d1x score failed (see analysis)"
  say "F-CF d1x scored: env6-R137/analysis/c1_fcf_score_d1x_d.txt"; fi
# 4d. the 2x2 cell: nearest-first x shortest (descriptive, pre-registered in ROBUSTNESS_PLAN)
launch o1_nearshort_d_x 80 "$EVO" "${CY[@]}" --pose-rule shortest --low-level "$LL" --forecast live --forecast-k "$K" \
  --trees 60 --arms nearest --extra-trees; rc=$?
[ $rc -eq 1 ] && hold "o1_nearshort_d_x failed"; [ $rc -eq 0 ] && check o1_nearshort_d_x
if [ $rc -eq 0 ]; then
  launch o1_nearshort_d "$(dur o1_nearshort_d_x)" "$EVO" "${CY[@]}" --pose-rule shortest --low-level "$LL" --forecast live \
    --forecast-k "$K" --trees 60 --arms nearest; rc=$?
  [ $rc -eq 1 ] && hold "o1_nearshort_d failed"; [ $rc -eq 0 ] && check o1_nearshort_d
fi
unwatch
say "chain_o3 done: the last runs before the leave (SKIPPED / KILLED lines above, if any); watch.conf emptied -> STOP"
