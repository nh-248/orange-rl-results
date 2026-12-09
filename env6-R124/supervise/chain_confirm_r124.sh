#!/bin/bash
# R125 / R126 confirmation run (user 2026-11-30, in agri-ws-e1's session: "as this difference is within noise i'd rather go
# with this: optionally, re-run the end model once for about an hour first"; ROBUSTNESS_PLAN). Waits until chain_fk_r124 is
# done AND its last run is logged (handoff/fk_d_s1.ok), then ONE fresh evaluation in 6-R124 of the basket seed-0 models on
# the validation trees 9000-9029, in its own folder (--arms nearest,learned -> eval_v6_armsnearest-learned: no reused
# records). The evaluator always runs nearest-first (budget calibration) and the seed's save-best model with its end model:
# nearest, save-best and END, ~2.25 h. Pre-set reading on the END model only (plan). Then STOP: the camera block starts
# only on its own decision.
R="$HOME/agri_ws/experiment_results/env6-R124"; D="$R/supervise"; H="$D/handoff"
LOG="$D/chain_confirm_r124.log"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
PKG="$HOME/agri_ws/src/orange_rl/orange_rl"
INST="$HOME/agri_ws/install/orange_rl/lib/python3.10/site-packages/orange_rl"
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
stop() { say "STOP: $*"; exit 1; }
cd "$HOME/agri_ws" || exit 1
source /opt/ros/iron/setup.bash
source install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$HOME/cyclonedds_lo.xml"
busy() { pgrep -f "^(/usr/bin/|/bin/)?bash [^ ]*scripts/supervise\.sh " > /dev/null || pgrep -x gzserver > /dev/null; }
stale() { local d=0
  for f in "$PKG"/*.py; do cmp -s "$f" "$INST/$(basename "$f")" || { say "stale install: $(basename "$f")"; d=1; }; done; return $d; }
say "waiting for chain_fk_r124 done + handoff/fk_d_s1.ok (pid $$)"
until grep -q "chain_fk_r124 done" "$D/chain_fk_r124.log" 2>/dev/null && [ -f "$H/fk_d_s1.ok" ]; do
  grep -qE "^[0-9-]{10} [0-9:]{8} STOP: " "$D/chain_fk_r124.log" 2>/dev/null && stop "chain_fk_r124 stopped"
  sleep 120
done
sleep 60
busy && stop "a simulator/supervisor is running"
stale || stop "source differs from install"
grep -q '^ENV_REVISION = "6-R124"' "$INST/env_revision.py" || stop "installed ENV_REVISION is not 6-R124"
say "START confirm_end_b_s0"
"$SUP" confirm_end_b_s0 python3 "$PKG/run_hier_eval_only.py" --arms nearest,learned --models hier_v9if --seeds 0 \
  --policies-from 6-R88; rc=$?
say "END confirm_end_b_s0: supervise exit code $rc"
[ $rc -eq 0 ] || stop "confirm_end_b_s0 failed"
say "chain_confirm_r124 done (log the reading first; the camera block waits for its own decision)"
