#!/bin/bash
# User 2026-11-30 ("yes agreed to this"): start the camera block automatically once the confirmation reading is logged.
D="$HOME/agri_ws/experiment_results/env6-R124/supervise"; H="$D/handoff"
echo "$(date '+%F %T') waiting for handoff/confirm_end.ok (pid $$)" >> "$D/launch_cam.log"
until [ -f "$H/confirm_end.ok" ]; do
  grep -qE "^[0-9-]{10} [0-9:]{8} STOP: " "$D/chain_confirm_r124.log" 2>/dev/null && { echo "$(date '+%F %T') STOP: chain_confirm stopped" >> "$D/launch_cam.log"; exit 1; }
  sleep 120
done
cd "$D" && touch "$H/cam_start.ok" && nohup setsid bash chain_cam1_r124.sh > chain_cam1_r124.nohup 2>&1 < /dev/null &
echo "$(date '+%F %T') launched chain_cam1_r124" >> "$D/launch_cam.log"
