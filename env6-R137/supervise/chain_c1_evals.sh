#!/bin/bash
# C1 EVALUATIONS (user 2026-12-06: "Go"): [camera] 6-R137 under the contact-aware objective class C1 (run_contact_eval.py;
# ClusterFullTreeContactEnv; outputs *_contact). No training. 60 trees 9000-9059. Each run must pass cam_check.py (pre-set
# health limits), else HOLD; ledger entries are written as results land (the overnight auto-continue rule).
#   (a) order rules, pose rule SHORTEST (the camera low level after R142): c1_rules_b / c1_rules_d (every rule; + tsp in d)
#       -> the order comparison base under C1 and the order learner's rho (the best rule's marketable fruit/h)
#   (b) pose arms, nearest-first: c1_rand_b/d (random), c1_sel_b/d (the 6-R88 full-knowledge selector), c1_oracle_b/d
#       ([oracle]); the shortest arm = the nearest row of (a). The comparison base for the C1 pose selector.
#   then STOP: the C1 pose-selector training waits for its own go (win-rule reading frozen first).
R="$HOME/agri_ws/experiment_results/env6-R137"; D="$R/supervise"; AN="$HOME/agri_ws/experiment_results/env6-R124/analysis"
LOG="$D/chain_c1_evals.log"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
REPO="$HOME/agri_ws/src/orange_rl"; PKG="$REPO/orange_rl"
INST="$HOME/agri_ws/install/orange_rl/lib/python3.10/site-packages/orange_rl"
EVC="$PKG/run_contact_eval.py"; LLD="$R/lowlevel_v4d_ft_lambda0.0_seed0_selected"
B=(--perception --trees 60 --policies-from 6-R88)
DD=(--perception --direct --trees 60 --low-level "$LLD" --policies-from 6-R88)
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
stop() { say "STOP: $*"; exit 1; }
hold() { say "HOLD: $* (agri-ws-17 / the user decides)"; exit 1; }
cd "$HOME/agri_ws" || exit 1
source /opt/ros/iron/setup.bash; source install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$HOME/cyclonedds_lo.xml"
busy() { pgrep -f "^(/usr/bin/|/bin/)?bash [^ ]*scripts/supervise\.sh " > /dev/null || pgrep -x gzserver > /dev/null; }
stale() { local d=0
  for f in "$PKG"/*.py; do cmp -s "$f" "$INST/$(basename "$f")" || { say "stale install: $(basename "$f")"; d=1; }; done; return $d; }
done_ok() { grep -qE "^[0-9-]{10} [0-9:]{8} END $1: supervise exit code 0$" "$LOG" 2>/dev/null; }
launch() { local name=$1; shift
  if done_ok "$name"; then say "skip $name (already finished)"; return 0; fi
  sleep 120
  if busy; then stop "another simulator/supervisor is running before $name"; fi
  if ! stale; then stop "source differs from install before $name"; fi
  grep -q '^ENV_REVISION = "6-R137"' "$INST/env_revision.py" || stop "installed ENV_REVISION is not 6-R137"
  grep -q '^OBJECTIVE_REVISION = "C1"' "$INST/contact_aware.py" || stop "installed OBJECTIVE_REVISION is not C1"
  say "START $name: $SUP $name python3 $*"; "$SUP" "$name" python3 "$@"; local rc=$?; say "END $name: supervise exit code $rc"; return $rc; }
curves() { grep -o "curves saved to [^ ]*" "$D/$1/job.log" 2>/dev/null | tail -n 1 | cut -d' ' -f4; }
check() { local c; c=$(curves "$1"); [ -n "$c" ] && [ -f "$c" ] || hold "$1: no curves file"
  case "$c" in *_contact/*) ;; *) hold "$1: curves not in a *_contact folder ($c)";; esac
  python3 -c "import json,sys; m=json.load(open(sys.argv[1]))['meta']; sys.exit(0 if (m.get('objective') or {}).get('objective_revision')=='C1' else 1)" "$c" \
    || hold "$1: META objective is not C1"
  mkdir -p "$R/analysis"
  python3 "$AN/cam_check.py" "$c" "$1" > "$R/analysis/auto_$1.txt" 2>&1 || hold "$1: $(tail -n 1 "$R/analysis/auto_$1.txt")"
  say "health limits PASS $1 (env6-R137/analysis/auto_$1.txt)"; }
say "chain started (pid $$)"
git -C "$REPO" diff --quiet HEAD -- orange_rl/ offline_checks/ || stop "uncommitted changes in orange_rl/ or offline_checks/"
# (a) order rules under C1, shortest poses
launch c1_rules_b "$EVC" "${B[@]}"  --pose-rule shortest || hold "c1_rules_b failed"; check c1_rules_b
launch c1_rules_d "$EVC" "${DD[@]}" --pose-rule shortest || hold "c1_rules_d failed"; check c1_rules_d
# (b) pose arms under C1, nearest-first
launch c1_rand_b   "$EVC" "${B[@]}"  --arms nearest --pose-rule random || hold "c1_rand_b failed";   check c1_rand_b
launch c1_rand_d   "$EVC" "${DD[@]}" --arms nearest --pose-rule random || hold "c1_rand_d failed";   check c1_rand_d
launch c1_sel_b    "$EVC" "${B[@]}"  --arms nearest || hold "c1_sel_b failed";    check c1_sel_b
launch c1_sel_d    "$EVC" "${DD[@]}" --arms nearest || hold "c1_sel_d failed";    check c1_sel_d
launch c1_oracle_b "$EVC" "${B[@]}"  --arms nearest --pose-rule oracle || hold "c1_oracle_b failed"; check c1_oracle_b
launch c1_oracle_d "$EVC" "${DD[@]}" --arms nearest --pose-rule oracle || hold "c1_oracle_d failed"; check c1_oracle_d
say "chain_c1_evals done: C1 order rules + pose arms -> STOP; the C1 pose-selector training waits for its own go"
