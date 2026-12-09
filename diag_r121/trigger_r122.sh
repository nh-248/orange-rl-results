#!/bin/bash
# R122 trigger test (user 2026-11-29 "Yes, run the test"). Isolated diagnostic in diag_r121 (ORANGE_RL_RESULTS).
B="$HOME/agri_ws/experiment_results/diag_r121"; L="$B/logs"
export ORANGE_RL_RESULTS="$B"
cd "$HOME/agri_ws" || exit 1
source /opt/ros/iron/setup.bash
source install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$HOME/cyclonedds_lo.xml"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
( until grep -q "You can start planning now" "$B"/env6-R119/supervise/trigger_test/moveit_1.log 2>/dev/null; do sleep 2; done
  sleep 3
  ros2 bag record -o "$L/bag_trigger" /joint_states /joint_trajectory_controller/controller_state > "$L/bag_trigger.log" 2>&1 & ) &
MAX_RESTARTS=0 "$SUP" trigger_test python3 "$B/trigger_test.py" "$L/trigger_test.npz"
rc=$?
pkill -INT -f "ros2 bag record -o $L/bag_trigger"
echo "$(date '+%F %T') trigger test done rc=$rc" >> "$L/trigger.log"
