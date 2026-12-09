#!/bin/bash
# N9 pose oracle in 6-R88 [full knowledge] (user, 2026-11-18: "agree on this, add it to the queue please",
# "lets go ahead with coding n9"). Waits for chain_n6_r88.sh (pid 932108). Then, only if it ended with
# "chain done" and nothing else holds the simulator:
#   1. applies n9_pose_oracle.patch (pose_rules.py 'oracle', run_fulltree_diagnostic.py --baseline oracle,
#      offline_checks/check_pose_oracle.py), runs the oracle check + the earlier checks (reverting on failure),
#      commits, rebuilds, checks src == install;
#   2. ll_oracle   = run_fulltree_diagnostic.py --baseline oracle            (basket; flags as N2p)
#   3. ll_oracle_d = run_fulltree_diagnostic.py --direct --baseline oracle   (fruit to fruit)
# Rows oracle_pose[_direct]_v4env in results_lowlevel_baselines.{csv,json}; read by N9's pre-set rule.
D="$HOME/agri_ws/experiment_results/env6-R88/supervise"
LOG="$D/chain_n7_r88.log"; N6LOG="$D/chain_n6_r88.log"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
REPO="$HOME/agri_ws/src/orange_rl"; PKG="$REPO/orange_rl"
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
cd "$HOME/agri_ws" || exit 1
source /opt/ros/iron/setup.bash
source install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$HOME/cyclonedds_lo.xml"
busy() { pgrep -f "^(/usr/bin/|/bin/)?bash [^ ]*scripts/supervise\.sh " > /dev/null || pgrep -x gzserver > /dev/null; }
stale() { local d=0
  for f in "$PKG"/*.py; do
    cmp -s "$f" "$HOME/agri_ws/install/orange_rl/lib/python3.10/site-packages/orange_rl/$(basename "$f")" || { say "stale install: $(basename "$f")"; d=1; }
  done; return $d; }
stop() { say "STOP: $*"; exit 1; }
launch() { local name=$1; shift; sleep 120
  if busy; then stop "another simulator/supervisor is running before $name"; fi
  if ! stale; then stop "source differs from install before $name"; fi
  say "START $name: $SUP $name python3 $*"; "$SUP" "$name" python3 "$@"; local rc=$?; say "END $name: supervise exit code $rc"; return $rc; }
say "chain started (pid $$); waiting for chain_n6_r88 (pid 932108)"
while kill -0 932108 2>/dev/null; do sleep 60; done
say "chain_n6_r88 ended"
grep -q "chain done" "$N6LOG" || stop "chain_n6_r88 did not finish (see its log); nothing patched or launched"
sleep 120
if busy; then stop "a simulator/supervisor is still running; nothing patched"; fi
cd "$REPO" || stop "no repo"
patch -p0 --dry-run < "$D/n9_pose_oracle.patch" >> "$LOG" 2>&1 || stop "the oracle patch does not apply cleanly"
patch -p0 < "$D/n9_pose_oracle.patch" >> "$LOG" 2>&1 || stop "patch failed"
say "oracle patch applied"
for c in check_pose_oracle.py check_ll_finetune.py check_no_carry_down.py; do
  if ! python3 "$REPO/offline_checks/$c" >> "$LOG" 2>&1; then
    patch -p0 -R < "$D/n9_pose_oracle.patch" >> "$LOG" 2>&1; stop "offline check $c FAILED; patch reverted"
  fi
done
say "offline checks ALL PASS"
git -C "$REPO" add offline_checks/check_pose_oracle.py >> "$LOG" 2>&1
git -C "$REPO" commit -q -m "N9 pose oracle: pose_rules 'oracle' + run_fulltree_diagnostic.py --baseline oracle

Eval-only headroom bound, not a deployable rule: before each attempt every legal pose's stand-off
move is PLANNED (plan_only, same planner settings and speed), the cheapest (plan + trajectory time)
is executed with a fresh plan; the probes run before env.step, so they are not charged to the tree
time; every decision is logged. POSE_RULES (--pose-rule) unchanged. check_pose_oracle.py ALL PASS.
Applied by chain_n7_r88.sh after chain_n6.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- orange_rl/pose_rules.py orange_rl/run_fulltree_diagnostic.py offline_checks/check_pose_oracle.py >> "$LOG" 2>&1 \
  || stop "git commit of the oracle patch failed (patch applied, not built)"
say "oracle patch committed: $(git -C "$REPO" log --oneline -1)"
cd "$HOME/agri_ws" || exit 1
colcon build --packages-select orange_rl >> "$LOG" 2>&1 || stop "colcon build failed"
stale || stop "install still differs from src after the build"
say "rebuilt; src == install"
launch ll_oracle "$PKG/run_fulltree_diagnostic.py" --baseline oracle || stop "ll_oracle failed; direct not started"
launch ll_oracle_d "$PKG/run_fulltree_diagnostic.py" --direct --baseline oracle || stop "ll_oracle_d failed"
say "chain done (N9 pose oracle, both cycles)"
