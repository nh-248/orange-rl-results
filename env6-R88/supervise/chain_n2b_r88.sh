#!/bin/bash
# N2 (basket part) in 6-R88: V1 = the basket rules (user, 2026-11-16: "yes" to chaining it after V2).
# Same command as the 6-R61 V1 (rules_v6, R69). Waits for the V2 chain (pid 655792); launches only if
# (gates): train_ll4_s0 ended with supervise exit code 0 AND its selected pose selector exists in env6-R88;
# no other simulator; install = src. V1 does not depend on V2's outcome.
D="$HOME/agri_ws/experiment_results/env6-R88/supervise"
LOG="$D/chain_n2b_r88.log"; N1="$D/chain_n1_r88.log"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
PKG="$HOME/agri_ws/src/orange_rl/orange_rl"
LL="$HOME/agri_ws/experiment_results/env6-R88/lowlevel_v4_lambda0.0_seed0_selected.zip"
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
stop() { say "STOP: $*; V1 NOT started"; exit 1; }
say "chain started (pid $$); waiting for the V2 chain (pid 655792)"
while kill -0 655792 2>/dev/null; do sleep 60; done
say "V2 chain ended"
grep -q "END train_ll4_s0: supervise exit code 0" "$N1" || stop "train_ll4_s0 did not end with exit code 0 (see chain_n1_r88.log)"
[ -f "$LL" ] || stop "no selected basket pose selector at $LL"
sleep 120
busy && stop "another simulator/supervisor is running"
stale || stop "source differs from install"
say "START rules_v6: $SUP rules_v6 python3 $PKG/run_hier_eval_only.py"
"$SUP" rules_v6 python3 "$PKG/run_hier_eval_only.py"
say "END rules_v6: supervise exit code $?"
say "chain done (V1 in 6-R88)"
