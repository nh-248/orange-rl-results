#!/bin/bash
# N2p + S1 in 6-R88 after V1 (user, 2026-11-17: "lets go with this: (b) Reduced S1"; pose-level
# heuristics first, system level V1h / V2h only if the pose-level verdict changes from 6-R61).
# Waits for the V1 chain (pid 655935). Then, only if V1 ended with supervise exit code 0 and nothing
# else holds the simulator:
#   1. applies s1_no_carry_down.patch (CARRY_DOWN switch, default on; --no-carry-down), kept out of
#      src until now so a V1 restart could not trip the stale-install guard (agri-ws-e1, 2026-11-17);
#   2. runs the offline checks (new switch + R85 release + R88 validity); on a failure reverts the patch;
#   3. commits the two patched files (clean provenance hash), rebuilds orange_rl, checks src == install;
#   4. N2p: ll_random, ll_random_d, ll_shortest, ll_shortest_d (as R64 / R66 / R67);
#   5. S1: rules_v6d_nocarrydown = run_hier_eval_only.py --direct --no-carry-down --arms nearest,quickest.
D="$HOME/agri_ws/experiment_results/env6-R88/supervise"
LOG="$D/chain_n3_r88.log"; V1LOG="$D/chain_n2b_r88.log"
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
say "chain started (pid $$); waiting for the V1 chain (pid 655935)"
while kill -0 655935 2>/dev/null; do sleep 60; done
say "V1 chain ended"
grep -q "END rules_v6: supervise exit code 0" "$V1LOG" || stop "V1 (rules_v6) did not end with exit code 0; nothing patched or launched"
sleep 120
if busy; then stop "a simulator/supervisor is still running after V1; nothing patched"; fi
cd "$REPO" || stop "no repo"
patch -p0 --dry-run < "$D/s1_no_carry_down.patch" >> "$LOG" 2>&1 || stop "the S1 patch does not apply cleanly"
patch -p0 < "$D/s1_no_carry_down.patch" >> "$LOG" 2>&1 || stop "patch failed"
say "S1 patch applied"
for c in check_no_carry_down.py check_release_direct.py check_validity_gripper.py; do
  if ! python3 "$REPO/offline_checks/$c" >> "$LOG" 2>&1; then
    patch -p0 -R < "$D/s1_no_carry_down.patch" >> "$LOG" 2>&1; stop "offline check $c FAILED; patch reverted"
  fi
done
say "offline checks ALL PASS"
# provenance (agri-ws-e1): commit the patched files so every run below carries a clean hash
git -C "$REPO" commit -q -m "S1 switch: CARRY_DOWN (default True, no bump) + run_hier_eval_only.py --no-carry-down

Drop-rule sensitivity run (ROBUSTNESS_PLAN S1, R94): release without the R85 descent,
own folder and META carry_down False, not for training. Applied by chain_n3_r88.sh after V1;
check_no_carry_down.py, check_release_direct.py, check_validity_gripper.py ALL PASS.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- orange_rl/cluster_full_tree_env.py orange_rl/run_hier_eval_only.py >> "$LOG" 2>&1 \
  || stop "git commit of the S1 patch failed (patch applied, not built)"
say "S1 patch committed: $(git -C "$REPO" log --oneline -1)"
cd "$HOME/agri_ws" || exit 1
colcon build --packages-select orange_rl >> "$LOG" 2>&1 || stop "colcon build failed"
stale || stop "install still differs from src after the build"
say "rebuilt; src == install"
# any failed run stops the chain (agri-ws-e1): a crash could come from the freshly built code
launch ll_random "$PKG/run_fulltree_diagnostic.py" --baseline random || stop "ll_random failed; rest not started"
launch ll_random_d "$PKG/run_fulltree_diagnostic.py" --direct --baseline random || stop "ll_random_d failed; rest not started"
launch ll_shortest "$PKG/run_fulltree_diagnostic.py" --baseline shortest || stop "ll_shortest failed; rest not started"
launch ll_shortest_d "$PKG/run_fulltree_diagnostic.py" --direct --baseline shortest || stop "ll_shortest_d failed; S1 not started"
launch rules_v6d_nocarrydown "$PKG/run_hier_eval_only.py" --direct --no-carry-down --arms nearest,quickest || stop "rules_v6d_nocarrydown failed"
say "chain done"
