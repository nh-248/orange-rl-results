#!/bin/bash
# N5 / L1p: the CAMERA-TRAINED pose selector, revision 6-R137, both cycles, seed 0 (user decisions: L1p 2026-11-10 with
# the 2026-12-04 clause "no win -> shortest per cycle"; "train both" re-confirmed 2026-12-04; go given 2026-12-04 in
# agri-ws-e1's session, to be confirmed in agri-ws-17's session before launch). [camera] only.
#   0. guards: installed ENV_REVISION 6-R137, simulator idle, src clean
#   1. smokes  smoke_ll4pt / smoke_ll4dpt   train_pose_selector_camera.py --smoke (300 steps, 3 eval trees, fresh)
#              PASS = exit 0, no Traceback, a smoke model with meta hidden_input + travel_input True and env_revision 6-R137
#   2. train   train_ll4pt_s0 / train_ll4dpt_s0   train_pose_selector_camera.py [--direct] --seeds 0 (5,000 primitives,
#              hidden-corridor input + joint-travel input ON, rho learned, as L1); gate: exit 0, the END model
#              (<stem>_final) and its meta exist with the inputs on and env_revision 6-R137
#   3. evaluate n5_c_b / n5_c_d  run_hier_eval_only.py --perception --trees 60 --arms nearest --low-level <C>
#              (+ --direct and the fruit-to-fruit cycle), trees 9000-9059, nearest-first: the same flags as the g1_* arms
#              except --policies-from (C is trained in 6-R137). C = the END model, NAMED IN ADVANCE (the trainer's
#              best-vs-final selection uses validation trees 9000-9029, half of the comparison trees -> not used for
#              the reading; best and _selected are reported descriptively only). Each run must pass cam_check.py.
#   then STOP: the L1p reading (frozen script, written before any C result) is logged; follow-ups (seed 1, controls B /
#   A) only after a win and the user's go.
R="$HOME/agri_ws/experiment_results/env6-R137"; D="$R/supervise"; AN124="$HOME/agri_ws/experiment_results/env6-R124/analysis"
LOG="$D/chain_n5_r137.log"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
REPO="$HOME/agri_ws/src/orange_rl"; PKG="$REPO/orange_rl"
INST="$HOME/agri_ws/install/orange_rl/lib/python3.10/site-packages/orange_rl"
TRN="$PKG/train_pose_selector_camera.py"; EV="$PKG/run_hier_eval_only.py"
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
stop() { say "STOP: $*"; exit 1; }
hold() { say "HOLD: $* (agri-ws-17 / the user decides)"; exit 1; }
cd "$HOME/agri_ws" || exit 1
source /opt/ros/iron/setup.bash
source install/setup.bash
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
  grep -q '^ENV_REVISION = "6-R137"' "$INST/env_revision.py" || stop "installed ENV_REVISION is not 6-R137 before $name"
  say "START $name: $SUP $name python3 $*"; "$SUP" "$name" python3 "$@"; local rc=$?; say "END $name: supervise exit code $rc"; return $rc; }
meta_ok() {   # $1 meta json: hidden + travel inputs on, revision 6-R137
  python3 - "$1" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))
ok = bool(m.get('hidden_input')) and bool(m.get('travel_input')) and m.get('env_revision') == '6-R137'
print(f"meta {sys.argv[1]}: hidden_input {m.get('hidden_input')} travel_input {m.get('travel_input')} env_revision {m.get('env_revision')}")
sys.exit(0 if ok else 1)
EOF
}
curves() { grep -o "curves saved to [^ ]*" "$D/$1/job.log" 2>/dev/null | tail -n 1 | cut -d' ' -f4; }
check() { local c; c=$(curves "$1"); [ -n "$c" ] && [ -f "$c" ] || hold "$1: no curves file"
  mkdir -p "$R/analysis"
  python3 "$AN124/cam_check.py" "$c" "$1" > "$R/analysis/auto_$1.txt" 2>&1 || hold "$1: $(tail -n 1 "$R/analysis/auto_$1.txt")"
  say "health limits PASS $1 (env6-R137/analysis/auto_$1.txt)"; }
say "chain started (pid $$)"
grep -q '^ENV_REVISION = "6-R137"' "$INST/env_revision.py" || stop "installed ENV_REVISION is not 6-R137"
git -C "$REPO" diff --quiet HEAD -- orange_rl/ offline_checks/ || stop "uncommitted changes in orange_rl/ or offline_checks/"
# 1. smokes
launch smoke_ll4pt  "$TRN" --smoke --seeds 0          || hold "smoke_ll4pt failed"
launch smoke_ll4dpt "$TRN" --direct --smoke --seeds 0 || hold "smoke_ll4dpt failed"
for s in smoke_ll4pt smoke_ll4dpt; do grep -q Traceback "$D/$s/job.log" && hold "$s: Traceback"; done
for M in "$R"/lowlevel_smoke_v4pt_lambda0.0_seed0_final_meta.json "$R"/lowlevel_smoke_v4dpt_lambda0.0_seed0_final_meta.json; do
  [ -f "$M" ] && meta_ok "$M" >> "$LOG" 2>&1 || hold "smoke: $(basename "$M") missing, or inputs off / not 6-R137 (see the log)"; done
say "smokes PASS"
# 2. training, seed 0, both cycles
launch train_ll4pt_s0  "$TRN" --seeds 0          || hold "train_ll4pt_s0 failed"
launch train_ll4dpt_s0 "$TRN" --direct --seeds 0 || hold "train_ll4dpt_s0 failed"
CB="$R/lowlevel_v4pt_lambda0.0_seed0_final"; CD="$R/lowlevel_v4dpt_lambda0.0_seed0_final"
for c in "$CB" "$CD"; do [ -f "$c.zip" ] && [ -f "${c}_meta.json" ] || hold "$(basename "$c"): END model missing"
  meta_ok "${c}_meta.json" >> "$LOG" 2>&1 || hold "$(basename "$c"): meta check failed"; done
say "training PASS (END models present, inputs on, 6-R137)"
# 3. evaluation of C (the END model, named in advance), nearest-first, 60 trees
launch n5_c_b "$EV" --perception --trees 60 --arms nearest --low-level "$CB" || hold "n5_c_b failed"; check n5_c_b
launch n5_c_d "$EV" --direct --perception --trees 60 --arms nearest --low-level "$CD" || hold "n5_c_d failed"; check n5_c_d
say "chain_n5_r137 done: C evaluated in both cycles -> STOP; the L1p reading (frozen script) is logged before any follow-up"
