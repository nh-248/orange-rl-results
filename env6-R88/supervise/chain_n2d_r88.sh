#!/bin/bash
# N2 (fruit-to-fruit part) in 6-R88: V2 = the fruit-to-fruit rules (user, 2026-11-16: "can you automatically
# start fruit-to-fruit on your own"). Same command as the 6-R61 V2 (rules_v6d, R70). Waits for the N1 chain
# (pid 649233); launches only if (gates): train_ll4d_s0 ended with supervise exit code 0 AND its selected
# pose selector exists in env6-R88 (the evaluator's default low level); no other simulator; install = src.
D="$HOME/agri_ws/experiment_results/env6-R88/supervise"
LOG="$D/chain_n2d_r88.log"; N1="$D/chain_n1_r88.log"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
PKG="$HOME/agri_ws/src/orange_rl/orange_rl"
LL="$HOME/agri_ws/experiment_results/env6-R88/lowlevel_v4d_lambda0.0_seed0_selected.zip"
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
stop() { say "STOP: $*; V2 NOT started"; exit 1; }
say "chain started (pid $$); waiting for the N1 chain (pid 649233)"
while kill -0 649233 2>/dev/null; do sleep 60; done
say "N1 chain ended"
grep -q "END train_ll4d_s0: supervise exit code 0" "$N1" || stop "train_ll4d_s0 did not end with exit code 0 (see chain_n1_r88.log)"
[ -f "$LL" ] || stop "no selected fruit-to-fruit pose selector at $LL"
sleep 120
busy && stop "another simulator/supervisor is running"
stale || stop "source differs from install"
say "START rules_v6d: $SUP rules_v6d python3 $PKG/run_hier_eval_only.py --direct"
"$SUP" rules_v6d python3 "$PKG/run_hier_eval_only.py" --direct
say "END rules_v6d: supervise exit code $?"
say "chain done (V2 in 6-R88)"
