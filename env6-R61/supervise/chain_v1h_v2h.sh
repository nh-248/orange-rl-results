#!/bin/bash
# Chain agreed 2026-11-13 (user asked agri-ws-17 to launch V1h then V2h after net_floor).
# Waits for net_floor's supervisor to exit, then runs V1h, then V2h, each under supervise.sh.
# Aborts (does not launch) if any other simulator or supervisor is running at launch time.
LOG="$HOME/agri_ws/experiment_results/env6-R61/supervise/chain_v1h_v2h.log"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
EVAL="$HOME/agri_ws/src/orange_rl/orange_rl/run_hier_eval_only.py"
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }

cd "$HOME/agri_ws" || exit 1
source /opt/ros/iron/setup.bash
source install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$HOME/cyclonedds_lo.xml"

wait_for() {   # wait until no supervise.sh process with this run name exists
  while pgrep -f "supervise.sh $1( |$)" > /dev/null; do sleep 60; done
}
busy() {       # any simulator or supervisor still alive?
  pgrep -f "supervise.sh" > /dev/null || pgrep -x gzserver > /dev/null
}
stale() {      # source differs from the install -> the evaluator would refuse to start
  local d=0
  for f in "$HOME"/agri_ws/src/orange_rl/orange_rl/*.py; do
    cmp -s "$f" "$HOME/agri_ws/install/orange_rl/lib/python3.10/site-packages/orange_rl/$(basename "$f")" || { say "stale install: $(basename "$f")"; d=1; }
  done
  return $d
}
launch() {     # name, args...
  local name=$1; shift
  sleep 180
  if busy; then say "ABORT $name: another simulator/supervisor is running"; pgrep -af "supervise.sh|gzserver" >> "$LOG"; exit 1; fi
  if ! stale; then say "ABORT $name: source differs from install"; exit 1; fi
  say "START $name: $SUP $name python3 $EVAL $*"
  "$SUP" "$name" python3 "$EVAL" "$@"
  say "END $name: supervise exit code $?"
}

say "chain started (pid $$); waiting for net_floor"
wait_for net_floor
say "net_floor supervisor exited"
launch rules_v6_poseshortest --pose-rule shortest
launch rules_v6d_poseshortest --direct --pose-rule shortest
say "chain done"
