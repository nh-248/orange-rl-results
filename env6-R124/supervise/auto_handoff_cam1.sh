#!/bin/bash
# Overnight auto-continue for chain_cam1_r124 (user 2026-12-02, agri-ws-17's session: "yes agreed" to "overnight continue up
# to gate 1, then a pause for review"). Replaces agri-ws-17's hand-off for these runs ONLY: cam_rules_d, cam_rep_b/d,
# cam_short_b/d, cam_rand_b/d, cam_oracle_b. When the chain waits at "WAIT for handoff/<run>.ok":
#   1. the run's curves file (its job.log "curves saved to") -> analysis/cam_check.py -> analysis/auto_<run>.txt;
#   2. the PRE-SET health limits in cam_check.py pass -> write handoff/<run>.ok (the chain continues);
#      fail, or no curves file -> HOLD: no hand-off, this script exits, agri-ws-17 decides.
# The ledger entries are written by agri-ws-17 IN ORDER the next morning, before any decision. Nothing past gate 1 runs:
# cam_oracle_d is the chain's last run, and the chain stops there by itself (gate 1, then the review with the user).
R="$HOME/agri_ws/experiment_results/env6-R124"; D="$R/supervise"; H="$D/handoff"; AN="$R/analysis"
CL="$D/chain_cam1_r124.log"; LOG="$D/auto_handoff_cam1.log"
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG" >> "$CL"; }
say "auto-handoff started (pid $$)"
for r in cam_rules_d cam_rep_b cam_rep_d cam_short_b cam_short_d cam_rand_b cam_rand_d cam_oracle_b; do
  [ -f "$H/$r.ok" ] && continue
  until grep -q "WAIT for handoff/$r.ok" "$CL"; do
    if grep -qE "^[0-9-]{10} [0-9:]{8} STOP: " "$CL" || ! pgrep -f "chain_cam1_r124.sh" > /dev/null; then
      say "AUTO: chain stopped or gone before $r; auto-handoff exits"; exit 1; fi
    sleep 60
  done
  [ -f "$H/$r.ok" ] && continue
  CUR=$(grep -o "curves saved to [^ ]*" "$D/$r/job.log" 2>/dev/null | tail -n 1 | cut -d' ' -f4)
  [ -n "$CUR" ] && [ -f "$CUR" ] || { say "AUTO HOLD $r: no curves file (agri-ws-17 decides)"; exit 1; }
  if python3 "$AN/cam_check.py" "$CUR" "$r" > "$AN/auto_$r.txt" 2>&1; then
    touch "$H/$r.ok"; say "AUTO handoff $r: health limits PASS (analysis/auto_$r.txt; ledger entry next morning)"
  else
    say "AUTO HOLD $r: $(tail -n 1 "$AN/auto_$r.txt") (agri-ws-17 decides)"; exit 1
  fi
done
say "auto-handoff done (last hand-off cam_oracle_b; the chain stops after cam_oracle_d at gate 1)"
