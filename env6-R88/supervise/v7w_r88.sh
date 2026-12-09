#!/bin/bash
# V7w (user approval 2026-11-27): the R111 selection-tree winners (R116 / R117) on the VALIDATION trees
# 9000-9029, full knowledge, 6-R88, so the headline learned sequencer is reported beside the end model and
# save-best. One seed per call so only the winners run; rules / save-best / end models are reused from the
# cache. Each call rewrites the folder's eval_curves json, so it is backed up before and after every call.
#   basket          hier_v9if  seed 0 @3000, seed 1 @4000
#   fruit to fruit  hier_v9ifd seed 0 @1000, seed 1 @3000   (--direct --low-level lowlevel_v4d_ft)
D="$HOME/agri_ws/experiment_results/env6-R88/supervise"; R="$HOME/agri_ws/experiment_results/env6-R88"
LOG="$D/v7w_r88.log"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
REPO="$HOME/agri_ws/src/orange_rl"; PKG="$REPO/orange_rl"
INST="$HOME/agri_ws/install/orange_rl/lib/python3.10/site-packages/orange_rl"
FT_LL="$R/lowlevel_v4d_ft_lambda0.0_seed0_selected"
EV="$PKG/run_hier_eval_only.py"
JB="$R/eval_v6/eval_curves_v6.json"; JD="$R/eval_v6_direct_llv4d_ft/eval_curves_v6_direct_llv4d_ft.json"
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
git -C "$REPO" diff --quiet HEAD -- orange_rl/ || stop "orange_rl/ has uncommitted changes"
grep -q '^ENV_REVISION = "6-R88"' "$PKG/env_revision.py" || stop "ENV_REVISION is not 6-R88"
say "V7w start (code $(git -C "$REPO" log --oneline -1 -- orange_rl/ | cut -c1-7))"
cp -n "$JB" "${JB%.json}_pre_v7w.json"; cp -n "$JD" "${JD%.json}_pre_v7w.json"
launch() { local name=$1 json=$2 out=$3; shift 3; sleep 60
  if busy; then stop "another simulator/supervisor is running before $name"; fi
  if ! stale; then stop "source differs from install before $name"; fi
  say "START $name: $SUP $name python3 $*"; "$SUP" "$name" python3 "$@"; local rc=$?; say "END $name: supervise exit code $rc"
  [ $rc -eq 0 ] && cp "$json" "$out" && say "saved $(basename "$out")"; return $rc; }
launch v7w_b_s0 "$JB" "${JB%.json}_v7w_seed0.json" "$EV" --models hier_v9if --seeds 0 --snapshots --snapshot-steps 3000 || stop "basket seed 0 failed"
launch v7w_b_s1 "$JB" "${JB%.json}_v7w_seed1.json" "$EV" --models hier_v9if --seeds 1 --snapshots --snapshot-steps 4000 || stop "basket seed 1 failed"
launch v7w_d_s0 "$JD" "${JD%.json}_v7w_seed0.json" "$EV" --direct --low-level "$FT_LL" --models hier_v9ifd --seeds 0 --snapshots --snapshot-steps 1000 || stop "fruit-to-fruit seed 0 failed"
launch v7w_d_s1 "$JD" "${JD%.json}_v7w_seed1.json" "$EV" --direct --low-level "$FT_LL" --models hier_v9ifd --seeds 1 --snapshots --snapshot-steps 3000 || stop "fruit-to-fruit seed 1 failed"
say "V7w done (4 winners on the validation trees)"
