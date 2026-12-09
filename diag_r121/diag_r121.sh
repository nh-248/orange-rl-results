#!/bin/bash
# R121 diagnostic (user 2026-11-29 "Yes, launch it"): replay [direct] [full knowledge] trees 9000-9008 (9008 = R109's
# glitch) with nearest-first (control) and hier_v9ifd_seed0 (save-best), 6-R88 models + selector, on the current
# install (full-knowledge code unchanged since 6-R88). Isolated results root diag_r121/ (ORANGE_RL_RESULTS), so
# nothing mixes with results; --cross-version only because the 6-R88 artefacts are read in a 6-R119 install.
# Side loggers once Gazebo + MoveIt are up: ros2 bag of /joint_states + the controller state; Gazebo contacts.
B="$HOME/agri_ws/experiment_results/diag_r121"; L="$B/logs"
export ORANGE_RL_RESULTS="$B"
cd "$HOME/agri_ws" || exit 1
source /opt/ros/iron/setup.bash
source install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$HOME/cyclonedds_lo.xml"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
EV="$HOME/agri_ws/src/orange_rl/orange_rl/run_hier_eval_only.py"
( until grep -q "You can start planning now" "$B"/env6-R119/supervise/diag_9008/moveit_1.log 2>/dev/null; do sleep 2; done
  sleep 5
  ros2 bag record -o "$L/bag_9008" /joint_states /joint_trajectory_controller/controller_state > "$L/bag.log" 2>&1 &
  echo $! > "$L/bag.pid"
  stdbuf -oL gz topic -e /gazebo/default/physics/contacts 2>"$L/contacts.err" | python3 -u "$B/contact_filter.py" > "$L/contacts.txt" &
  echo $! > "$L/contacts.pid" ) &
MAX_RESTARTS=0 "$SUP" diag_9008 python3 "$EV" --direct --low-level "$B/env6-R119/lowlevel_v4d_ft_lambda0.0_seed0_selected" \
  --models hier_v9ifd --seeds 0 --arms nearest,learned --trees 9 --cross-version
rc=$?
pkill -INT -f "ros2 bag record -o $L/bag_9008"; pkill -f "gz topic -e /gazebo/default/physics/contacts"
echo "$(date '+%F %T') diag done rc=$rc" >> "$L/diag.log"
