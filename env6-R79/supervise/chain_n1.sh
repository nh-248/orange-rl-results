#!/bin/bash
# N1 of the 6-R79 re-measure (user, 2026-11-15: "yes" to starting N1 straight after the smokes if they pass).
# Waits for the N0 chain (pid 574973), checks the pre-set pass rule (check_n0.py), then trains the two
# full-knowledge pose selectors one after the other, same flags as R63 / R65 (6-R61).
D="$HOME/agri_ws/experiment_results/env6-R79/supervise"
LOG="$D/chain_n1.log"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
DIAG="$HOME/agri_ws/src/orange_rl/orange_rl/run_fulltree_diagnostic.py"
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
cd "$HOME/agri_ws" || exit 1
source /opt/ros/iron/setup.bash
source install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$HOME/cyclonedds_lo.xml"
busy() { pgrep -f "^(/usr/bin/|/bin/)?bash [^ ]*scripts/supervise\.sh " > /dev/null || pgrep -x gzserver > /dev/null; }
stale() { local d=0
  for f in "$HOME"/agri_ws/src/orange_rl/orange_rl/*.py; do
    cmp -s "$f" "$HOME/agri_ws/install/orange_rl/lib/python3.10/site-packages/orange_rl/$(basename "$f")" || { say "stale install: $(basename "$f")"; d=1; }
  done; return $d; }
launch() { local name=$1; shift; sleep 180
  if busy; then say "ABORT $name: another simulator/supervisor is running"; exit 1; fi
  if ! stale; then say "ABORT $name: source differs from install"; exit 1; fi
  say "START $name: $SUP $name python3 $DIAG $*"; "$SUP" "$name" python3 "$DIAG" "$@"; say "END $name: supervise exit code $?"; }
say "chain started (pid $$); waiting for the N0 chain (pid 574973)"
while kill -0 574973 2>/dev/null; do sleep 60; done
say "N0 chain ended"
if ! python3 "$D/check_n0.py" >> "$LOG" 2>&1; then say "STOP: N0 failed its pass rule; N1 not started"; exit 1; fi
launch train_ll4_s0 --seeds 0
launch train_ll4d_s0 --direct --seeds 0
say "chain done (N1)"
