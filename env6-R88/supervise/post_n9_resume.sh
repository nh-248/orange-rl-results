#!/bin/bash
# One-time relaunch of the post_n9 SCORING steps (user, 2026-11-25: "yes permission granted" = relaunch
# post_n9 once if it stops on a simulator or connection failure). The patches + rebuild (steps 0-1 of
# post_n9_r88.sh) are already done (commit 9d62510), so this skips them and re-runs only the scoring steps
# whose END line with exit code 0 is missing from post_n9_r88.log. The SAME commands as post_n9_r88.sh:
# the evaluator reuses trees already saved for an arm, so it resumes instead of starting over.
# Use only after checking the stopped run's job.log / supervisor.log: infrastructure (GazeboLinkLost, stall,
# MoveIt/DDS not ready, simulator crash), NOT a Python error in our code. Refuses to run a second time.
D="$HOME/agri_ws/experiment_results/env6-R88/supervise"; R="$HOME/agri_ws/experiment_results/env6-R88"
LOG="$D/post_n9_r88.log"; ONCE="$D/post_n9_resume.used"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
PKG="$HOME/agri_ws/src/orange_rl/orange_rl"
INST="$HOME/agri_ws/install/orange_rl/lib/python3.10/site-packages/orange_rl"
FT_LL="$R/lowlevel_v4d_ft_lambda0.0_seed0_selected"
EV="$PKG/run_hier_eval_only.py"
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
stop() { say "STOP (resume): $*"; exit 1; }
[ -e "$ONCE" ] && { echo "already used once ($(cat "$ONCE")); ask the user"; exit 1; }
date '+%F %T' > "$ONCE"
say "RESUME post_n9 scoring (one-time relaunch, user permission 2026-11-25)"
cd "$HOME/agri_ws" || exit 1
source /opt/ros/iron/setup.bash
source install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$HOME/cyclonedds_lo.xml"
busy() { pgrep -f "^(/usr/bin/|/bin/)?bash [^ ]*scripts/supervise\.sh " > /dev/null || pgrep -x gzserver > /dev/null; }
stale() { local d=0
  for f in "$PKG"/*.py; do cmp -s "$f" "$INST/$(basename "$f")" || { say "stale install: $(basename "$f")"; d=1; }; done; return $d; }
done_ok() { grep -qE "^[0-9-]{10} [0-9:]{8} END $1: supervise exit code 0$" "$LOG"; }
launch() { local name=$1; shift
  if done_ok "$name"; then say "skip $name (already finished)"; return 0; fi
  sleep 120
  if busy; then stop "another simulator/supervisor is running before $name"; fi
  if ! stale; then stop "source differs from install before $name"; fi
  say "START $name: $SUP $name python3 $*"; "$SUP" "$name" python3 "$@"; local rc=$?; say "END $name: supervise exit code $rc"; return $rc; }
launch sel_v9if  "$EV" --selection-trees --arms nearest,learned --models hier_v9if --seeds 0,1 --snapshots --snapshot-steps 1000,2000,3000,4000,5000 || stop "basket selection-tree scoring failed"
launch sel_v9ifd "$EV" --direct --low-level "$FT_LL" --selection-trees --arms nearest,learned --models hier_v9ifd --seeds 0,1 --snapshots --snapshot-steps 1000,2000,3000,4000,5000,6000,7000,8000,9000,10000 || stop "fruit-to-fruit selection-tree scoring failed"
say "post_n9 done (after one resume)"
