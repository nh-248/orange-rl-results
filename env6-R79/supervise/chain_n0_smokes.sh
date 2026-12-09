#!/bin/bash
# N0 of the 6-R79 re-measure (user, 2026-11-15: "yes to the smoke run", typed in agri-ws-17's session).
# Runs smoke_ll4_r79 then smoke_ll4d_r79 under supervise.sh, same flags as the 6-R59/6-R61 smokes.
# Does not launch if another simulator or supervisor is running, or the install differs from src.
LOG="$HOME/agri_ws/experiment_results/env6-R79/supervise/chain_n0_smokes.log"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
DIAG="$HOME/agri_ws/src/orange_rl/orange_rl/run_fulltree_diagnostic.py"
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
cd "$HOME/agri_ws" || exit 1
source /opt/ros/iron/setup.bash
source install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$HOME/cyclonedds_lo.xml"
busy() { pgrep -f "^(/usr)?/bin/bash [^ ]*scripts/supervise.sh " > /dev/null || pgrep -x gzserver > /dev/null; }
stale() { local d=0
  for f in "$HOME"/agri_ws/src/orange_rl/orange_rl/*.py; do
    cmp -s "$f" "$HOME/agri_ws/install/orange_rl/lib/python3.10/site-packages/orange_rl/$(basename "$f")" || { say "stale install: $(basename "$f")"; d=1; }
  done; return $d; }
launch() { local name=$1; shift
  if busy; then say "ABORT $name: another simulator/supervisor is running"; pgrep -af "supervise.sh|gzserver" >> "$LOG"; exit 1; fi
  if ! stale; then say "ABORT $name: source differs from install"; exit 1; fi
  say "START $name: $SUP $name python3 $DIAG $*"; "$SUP" "$name" python3 "$DIAG" "$@"; say "END $name: supervise exit code $?"
  sleep 60; }
say "chain started (pid $$)"
launch smoke_ll4_r79 --smoke
launch smoke_ll4d_r79 --direct --smoke
say "chain done"
