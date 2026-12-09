#!/bin/bash
# Camera block, part 1, revision 6-R124 (user 2026-11-27: full permission to run until a crossroads; user back
# Sun 29 Nov 12:00; ROBUSTNESS_PLAN "PERMISSION 2026-11-27"). All [camera], 60 trees 9000-9059 (user 2026-11-19),
# pose selectors from 6-R88, trained under full knowledge, EVALUATED here via --policies-from 6-R88
# (env_revision.POLICIES_VALID_FROM; user 2026-11-29 "Re-evaluate, don't retrain").
# Standing rule (user 2026-11-27): every result is LOGGED before the next item starts -> after each run the
# chain waits for handoff/<run>.ok, written by agri-ws-17 after the ledger entry is committed.
# Re-running this script resumes: runs with "END <run>: supervise exit code 0" in the log are skipped.
#   1. V4  cam_rules_b    basket rules                       run_hier_eval_only.py --perception
#   2. V3  cam_rules_d    fruit-to-fruit rules               ... --direct --perception
#   3.     cam_rep_b      nearest-first replicate (noise)    ... --perception --arms nearest
#   4.     cam_rep_d      the same, fruit to fruit
#   5.     cam_short_b/d  shortest-move pose rule, nearest   ... --pose-rule shortest --arms nearest
#   6.     cam_rand_b/d   random pose rule, nearest          ... --pose-rule random --arms nearest
#   7. N9p cam_oracle_b/d [oracle] camera pose oracle       ... --pose-rule oracle --arms nearest
#   then STOP: gate 1 (N9p's pre-set rule) is the user's decision.
R88="$HOME/agri_ws/experiment_results/env6-R88"
R="$HOME/agri_ws/experiment_results/env6-R124"
D="$R/supervise"; H="$D/handoff"
mkdir -p "$H"
LOG="$D/chain_cam1_r124.log"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
REPO="$HOME/agri_ws/src/orange_rl"; PKG="$REPO/orange_rl"
INST="$HOME/agri_ws/install/orange_rl/lib/python3.10/site-packages/orange_rl"
EV="$PKG/run_hier_eval_only.py"
LL_B="$R/lowlevel_v4_lambda0.0_seed0_selected"        # linked from 6-R88 by chain_fk_r124
LL_D="$R/lowlevel_v4d_ft_lambda0.0_seed0_selected"
B=(--perception --trees 60 --policies-from 6-R88)
DD=(--direct --perception --trees 60 --low-level "$LL_D" --policies-from 6-R88)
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
done_ok() { grep -qE "^[0-9-]{10} [0-9:]{8} END $1: supervise exit code 0$" "$LOG" 2>/dev/null; }
gate() { [ -f "$H/$1.ok" ] && return 0
  say "WAIT for handoff/$1.ok (the result of $1 must be logged first)"
  while [ ! -f "$H/$1.ok" ]; do sleep 120; done; say "handoff $1 ok"; }
launch() { local name=$1; shift
  if done_ok "$name"; then say "skip $name (already finished)"; return 0; fi
  sleep 120
  if busy; then stop "another simulator/supervisor is running before $name"; fi
  if ! stale; then stop "source differs from install before $name"; fi
  say "START $name: $SUP $name python3 $*"; "$SUP" "$name" python3 "$@"; local rc=$?; say "END $name: supervise exit code $rc"; return $rc; }
say "chain started (pid $$)"
grep -q '^ENV_REVISION = "6-R124"' "$INST/env_revision.py" || stop "installed ENV_REVISION is not 6-R124"
git -C "$REPO" diff --quiet HEAD -- orange_rl/ offline_checks/ || stop "orange_rl/ or offline_checks/ has uncommitted changes"
for f in "$LL_B" "$LL_D"; do [ -f "$f.zip" ] && [ -f "${f}_meta.json" ] || stop "selector $f missing"; done
gate cam_start   # written after chain_fk_r124 is fully logged
say "settings check PASS (code $(git -C "$REPO" log --oneline -1 -- orange_rl/ | cut -c1-7))"
launch cam_rules_b  "$EV" "${B[@]}"  || stop "V4 cam_rules_b failed";  gate cam_rules_b
launch cam_rules_d  "$EV" "${DD[@]}" || stop "V3 cam_rules_d failed";  gate cam_rules_d
launch cam_rep_b    "$EV" "${B[@]}"  --arms nearest || stop "cam_rep_b failed";   gate cam_rep_b
launch cam_rep_d    "$EV" "${DD[@]}" --arms nearest || stop "cam_rep_d failed";   gate cam_rep_d
launch cam_short_b  "$EV" "${B[@]}"  --pose-rule shortest --arms nearest || stop "cam_short_b failed"; gate cam_short_b
launch cam_short_d  "$EV" "${DD[@]}" --pose-rule shortest --arms nearest || stop "cam_short_d failed"; gate cam_short_d
launch cam_rand_b   "$EV" "${B[@]}"  --pose-rule random --arms nearest || stop "cam_rand_b failed";  gate cam_rand_b
launch cam_rand_d   "$EV" "${DD[@]}" --pose-rule random --arms nearest || stop "cam_rand_d failed";  gate cam_rand_d
launch cam_oracle_b "$EV" "${B[@]}"  --pose-rule oracle --arms nearest || stop "N9p cam_oracle_b failed"; gate cam_oracle_b
launch cam_oracle_d "$EV" "${DD[@]}" --pose-rule oracle --arms nearest || stop "N9p cam_oracle_d failed"
say "chain_cam1 done: N9p both cycles -> gate 1 is the user's decision (STOP here)"
