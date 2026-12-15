#!/bin/bash
# IK-draw diagnostic (user 2026-12-11 "Run it"): after merge_order_c1.sh's smokes, 3 trees, fruit to fruit then basket.
D="$HOME/agri_ws/experiment_results/env6-R137/supervise"; R="$HOME/agri_ws/experiment_results/env6-R137"; LOG="$D/diag_chain.log"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
cd "$HOME/agri_ws" || exit 1; source /opt/ros/iron/setup.bash; source install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp; export CYCLONEDDS_URI="file://$HOME/cyclonedds_lo.xml"
say "diag_chain started (pid $$); waiting for merge_order_c1.sh"
until grep -qE "order-c1 merged; smokes done|STOP: smoke2" "$D/merge_order_c1.log"; do sleep 60; done
sleep 90; pgrep -x gzserver > /dev/null && { say "STOP: a simulator is still running"; exit 1; }
for s in d b; do
  if [ $s = d ]; then A=(--perception --direct --low-level "$R/lowlevel_v4dpt_contact_lambda0.0_seed0_final"); else A=(--perception --low-level "$R/lowlevel_v4pt_contact_lambda0.0_seed0_final"); fi
  say "START diag_ik_$s"; "$SUP" diag_ik_$s python3 "$D/diag_ik_draws.py" "${A[@]}" --trees 3; rc=$?; say "END diag_ik_$s: supervise exit code $rc"
  sleep 60
done
say "diag_chain done"
