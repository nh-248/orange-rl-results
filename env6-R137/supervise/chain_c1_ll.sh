#!/bin/bash
# C1 POSE SELECTOR: train + evaluate (user 2026-12-07: "Go ahead"; chained to start when chain_c1_evals ends).
# [camera] 6-R137, objective C1 (contact-aware). Seed 0, both cycles. The reading is the FROZEN win rule
# (env6-R137/analysis/c1_win_rule.py, sha256 f21c0fe904fa6dc0..., run names fixed there).
#   0. wait for "chain_c1_evals done" (any HOLD / STOP there -> hold here)
#   1. train_c1_ll_b / train_c1_ll_d: train_pose_selector_contact.py [--direct] --seeds 0 (5,000 primitives); gate: the
#      END model lowlevel_v4[d]pt_contact_lambda0.0_seed0_final + meta (objective C1, hidden + travel inputs, 6-R137)
#   2. c1_ll_b / c1_ll_d: run_contact_eval.py --perception [--direct] --trees 60 --arms nearest --low-level <END model>
#      (named in advance, as N5); cam_check health limits
#   then STOP: the win-rule reading is logged; nothing follows automatically.
R="$HOME/agri_ws/experiment_results/env6-R137"; D="$R/supervise"; AN="$HOME/agri_ws/experiment_results/env6-R124/analysis"
LOG="$D/chain_c1_ll.log"; PREV="$D/chain_c1_evals.log"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
REPO="$HOME/agri_ws/src/orange_rl"; PKG="$REPO/orange_rl"
INST="$HOME/agri_ws/install/orange_rl/lib/python3.10/site-packages/orange_rl"
TRC="$PKG/train_pose_selector_contact.py"; EVC="$PKG/run_contact_eval.py"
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
meta_ok() { python3 - "$1" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))
ok = (m.get('hidden_input') and m.get('travel_input') and m.get('env_revision') == '6-R137'
      and (m.get('objective_c') or {}).get('objective_revision') == 'C1' and m.get('rho_is') == 'marketable fruit per second')
print(f"meta {sys.argv[1]}: hidden {m.get('hidden_input')} travel {m.get('travel_input')} env {m.get('env_revision')} "
      f"objective {(m.get('objective_c') or {}).get('objective_revision')} rho_is {m.get('rho_is')}")
sys.exit(0 if ok else 1)
EOF
}
curves() { grep -o "curves saved to [^ ]*" "$D/$1/job.log" 2>/dev/null | tail -n 1 | cut -d' ' -f4; }
check() { local c; c=$(curves "$1"); [ -n "$c" ] && [ -f "$c" ] || hold "$1: no curves file"
  case "$c" in *_contact/*) ;; *) hold "$1: curves not in a *_contact folder";; esac
  python3 "$AN/cam_check.py" "$c" "$1" > "$R/analysis/auto_$1.txt" 2>&1 || hold "$1: $(tail -n 1 "$R/analysis/auto_$1.txt")"
  say "health limits PASS $1 (env6-R137/analysis/auto_$1.txt)"; }
say "chain started (pid $$); waiting for chain_c1_evals"
N0=$(grep -cE "HOLD: |STOP: " "$PREV" 2>/dev/null)
until grep -q "chain_c1_evals done" "$PREV" 2>/dev/null; do
  [ "$(grep -cE "HOLD: |STOP: " "$PREV")" -gt "$N0" ] && hold "chain_c1_evals held or stopped"
  sleep 120
done
git -C "$REPO" diff --quiet HEAD -- orange_rl/ offline_checks/ || stop "uncommitted changes in orange_rl/ or offline_checks/"
# 1. training, seed 0
launch train_c1_ll_b "$TRC" --seeds 0          || hold "train_c1_ll_b failed"
launch train_c1_ll_d "$TRC" --direct --seeds 0 || hold "train_c1_ll_d failed"
CB="$R/lowlevel_v4pt_contact_lambda0.0_seed0_final"; CD="$R/lowlevel_v4dpt_contact_lambda0.0_seed0_final"
for c in "$CB" "$CD"; do [ -f "$c.zip" ] && [ -f "${c}_meta.json" ] || hold "$(basename "$c"): END model missing"
  meta_ok "${c}_meta.json" >> "$LOG" 2>&1 || hold "$(basename "$c"): meta check failed"; done
say "training PASS (END models present; C1, inputs on, 6-R137)"
# 2. evaluation of the END models (named in advance)
launch c1_ll_b "$EVC" --perception --trees 60 --arms nearest --low-level "$CB" || hold "c1_ll_b failed"; check c1_ll_b
launch c1_ll_d "$EVC" --perception --direct --trees 60 --arms nearest --low-level "$CD" || hold "c1_ll_d failed"; check c1_ll_d
say "chain_c1_ll done: C1 pose selector trained and evaluated -> STOP; the frozen win rule (c1_win_rule.py) is read and logged"
