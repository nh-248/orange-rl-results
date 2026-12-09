#!/bin/bash
# N0s of the 6-R88 re-measure (user, 2026-11-16: "go ahead", typed in agri-ws-17's session).
# 1) R86: the other session's stepped-net simulator check (measure_net_floor.py --env-net, as R76);
# 2) smoke_ll4_r88, smoke_ll4d_r88 (same flags as the earlier smokes); then the pre-set N0 rule (check_n0.py).
# Does not launch if another simulator / supervisor is running or the install differs from src. N1 is NOT chained.
D="$HOME/agri_ws/experiment_results/env6-R88/supervise"
LOG="$D/chain_n0s.log"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
PKG="$HOME/agri_ws/src/orange_rl/orange_rl"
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
launch() { local name=$1; shift
  if busy; then say "ABORT $name: another simulator/supervisor is running"; exit 1; fi
  if ! stale; then say "ABORT $name: source differs from install"; exit 1; fi
  say "START $name: $SUP $name python3 $*"; "$SUP" "$name" python3 "$@"; say "END $name: supervise exit code $?"
  sleep 60; }
say "chain started (pid $$)"
launch net_envnet "$PKG/measure_net_floor.py" --env-net
launch smoke_ll4_r88 "$PKG/run_fulltree_diagnostic.py" --smoke
launch smoke_ll4d_r88 "$PKG/run_fulltree_diagnostic.py" --direct --smoke
python3 "$D/check_n0.py" >> "$LOG" 2>&1 && say "N0s smokes PASS" || say "N0s smokes FAIL"
say "chain finished (N1 not chained: carry-down decision first)"
