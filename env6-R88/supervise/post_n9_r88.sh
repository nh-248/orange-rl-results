#!/bin/bash
# After chain_n9 (user, 2026-11-24: "yes to both" = apply the two finished patches + rebuild when the chain
# ends, then launch the nearest-first replicates and the selection-tree scoring; ROBUSTNESS_PLAN
# "DECISIONS 2026-11-23" items 3 + 4, R111). Still in revision 6-R88, before the N11 + N12 bump.
#  0. wait until chain_n9_r88.log says "chain done" (a "STOP:" line -> exit, nothing applied)
#  1. apply ll_travel_input.patch (#1) then selection_trees.patch (#1b) (sha-checked, dry runs first),
#     colcon build, then the FULL offline suite (every offline_checks/check_*.py + check_supervise.sh);
#     any failure -> both patches reversed, rebuilt, STOP (nothing committed); pass -> one commit
#  2. rep_nearest_v6   run_hier_eval_only.py --arms nearest                          (basket replicate, 30 val trees)
#  3. rep_nearest_v6d  ... --direct --low-level <ft selector> --arms nearest          (fruit-to-fruit replicate)
#  4. sel_v9if         ... --selection-trees --arms nearest,learned --models hier_v9if --seeds 0,1 --snapshots
#                      --snapshot-steps 1000,...,5000                                  (selection trees 9200-9229)
#  5. sel_v9ifd        the same for fruit to fruit, snapshot steps 1000,...,10000
D="$HOME/agri_ws/experiment_results/env6-R88/supervise"; R="$HOME/agri_ws/experiment_results/env6-R88"
LOG="$D/post_n9_r88.log"; CHAIN_LOG="$D/chain_n9_r88.log"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
REPO="$HOME/agri_ws/src/orange_rl"; PKG="$REPO/orange_rl"
INST="$HOME/agri_ws/install/orange_rl/lib/python3.10/site-packages/orange_rl"
FT_LL="$R/lowlevel_v4d_ft_lambda0.0_seed0_selected"
EV="$PKG/run_hier_eval_only.py"
P1="$D/ll_travel_input.patch"; P2="$D/selection_trees.patch"
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
stop() { say "STOP: $*"; exit 1; }
say "waiting for chain_n9 (pid $$)"
while :; do
  grep -qE "^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9:]{8} STOP: " "$CHAIN_LOG" && stop "chain_n9 stopped; nothing applied (see $CHAIN_LOG)"
  grep -qE "^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9:]{8} chain done \(seed 1" "$CHAIN_LOG" && break
  sleep 300
done
say "chain_n9 done; starting"
cd "$HOME/agri_ws" || exit 1
source /opt/ros/iron/setup.bash
source install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$HOME/cyclonedds_lo.xml"
busy() { pgrep -f "^(/usr/bin/|/bin/)?bash [^ ]*scripts/supervise\.sh " > /dev/null || pgrep -x gzserver > /dev/null; }
stale() { local d=0
  for f in "$PKG"/*.py; do cmp -s "$f" "$INST/$(basename "$f")" || { say "stale install: $(basename "$f")"; d=1; }; done; return $d; }
sleep 60
busy && stop "a simulator/supervisor is still running"
git -C "$REPO" diff --quiet HEAD -- orange_rl/ offline_checks/ || stop "orange_rl/ or offline_checks/ has uncommitted changes"
[ "$(sha256sum "$P1" | cut -c1-8)" = "716b3abb" ] || stop "ll_travel_input.patch checksum changed"
[ "$(sha256sum "$P2" | cut -c1-8)" = "c362c585" ] || stop "selection_trees.patch checksum changed"
cd "$REPO" || exit 1
patch -p0 --dry-run < "$P1" >> "$LOG" 2>&1 || stop "dry run of #1 failed"
patch -p0 < "$P1" >> "$LOG" 2>&1 || stop "applying #1 failed"
patch -p0 --dry-run < "$P2" >> "$LOG" 2>&1 || { patch -p0 -R < "$P1" >> "$LOG" 2>&1; stop "dry run of #1b failed (#1 reversed)"; }
patch -p0 < "$P2" >> "$LOG" 2>&1 || { patch -p0 -R < "$P1" >> "$LOG" 2>&1; stop "applying #1b failed (#1 reversed)"; }
FILES=$(grep -h "^+++ " "$P1" "$P2" | awk '{print $2}' | sort -u | tr '\n' ' ')
say "patches applied: $FILES"
revert() { cd "$REPO"; patch -p0 -R < "$P2" >> "$LOG" 2>&1; patch -p0 -R < "$P1" >> "$LOG" 2>&1
  git -C "$REPO" status --short >> "$LOG"; (cd "$HOME/agri_ws" && colcon build --packages-select orange_rl >> "$LOG" 2>&1)
  stop "$1 (both patches reversed, rebuilt)"; }
(cd "$HOME/agri_ws" && colcon build --packages-select orange_rl >> "$LOG" 2>&1) || revert "colcon build failed"
stale || revert "install differs from source after the build"
say "rebuilt; running the full offline suite"
FAIL=0
for c in "$REPO"/offline_checks/check_*.py; do
  out=$(cd "$REPO" && timeout 900 python3 "$c" 2>&1); rc=$?
  if [ $rc -ne 0 ]; then FAIL=$((FAIL+1)); say "CHECK FAIL $(basename "$c") rc=$rc"; echo "$out" | tail -n 15 >> "$LOG"; fi
done
(cd "$REPO" && timeout 900 bash offline_checks/check_supervise.sh >> "$LOG" 2>&1) || { FAIL=$((FAIL+1)); say "CHECK FAIL check_supervise.sh"; }
[ $FAIL -eq 0 ] || revert "$FAIL offline check(s) failed"
say "full offline suite PASS"
git -C "$REPO" add -- $FILES && git -C "$REPO" commit -q -m "Apply ll_travel_input.patch (agri-ws-e1, R104: 12 joint-travel inputs for the camera pose selector; fixes three stale checks) and selection_trees.patch (agri-ws-e1, R111: --selection-trees, trees 9200-9229); full offline suite PASS; rebuilt

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $FILES || stop "git commit failed (patches applied + built, suite passed)"
say "committed $(git -C "$REPO" log --oneline -1)"
cd "$HOME/agri_ws" || exit 1
launch() { local name=$1; shift; sleep 120
  if busy; then stop "another simulator/supervisor is running before $name"; fi
  if ! stale; then stop "source differs from install before $name"; fi
  say "START $name: $SUP $name python3 $*"; "$SUP" "$name" python3 "$@"; local rc=$?; say "END $name: supervise exit code $rc"; return $rc; }
launch rep_nearest_v6  "$EV" --arms nearest || stop "basket nearest replicate failed"
launch rep_nearest_v6d "$EV" --direct --low-level "$FT_LL" --arms nearest || stop "fruit-to-fruit nearest replicate failed"
launch sel_v9if  "$EV" --selection-trees --arms nearest,learned --models hier_v9if --seeds 0,1 --snapshots --snapshot-steps 1000,2000,3000,4000,5000 || stop "basket selection-tree scoring failed"
launch sel_v9ifd "$EV" --direct --low-level "$FT_LL" --selection-trees --arms nearest,learned --models hier_v9ifd --seeds 0,1 --snapshots --snapshot-steps 1000,2000,3000,4000,5000,6000,7000,8000,9000,10000 || stop "fruit-to-fruit selection-tree scoring failed"
say "post_n9 done (patches #1 + #1b applied; nearest replicates; selection-tree scoring, both cycles)"
