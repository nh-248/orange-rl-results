#!/bin/bash
# Full-knowledge re-run in revision 6-R124 (R121's pre-set rule: the fix goes into both conditions, then the
# full-knowledge headline arms are re-run; user 2026-11-29: "Rules + headline learned", "Re-evaluate, don't
# retrain"). [full knowledge], validation trees 9000-9029, both cycles; the SAME commands as the 6-R88 runs
# (V1 / V2 rules, V7 / V7w models) plus --policies-from 6-R88 (the 6-R88 selectors and sequencers EVALUATED
# here, never trained; env_revision.POLICIES_VALID_FROM). The 6-R88 files are linked into env6-R124 with their
# 6-R88 stamps, so folder names match the 6-R88 runs. Every run waits for handoff/<run>.ok (logged first).
#   1. fk_b_s0  basket: all rules + hier_v9if seed 0 (save-best, end, R111 winner s0@3000)
#   2. fk_b_s1  basket: seed 1 (save-best, end, winner s1@4000); rules reused
#   3. fk_d_s0  fruit to fruit (--low-level the fine-tuned selector): all rules + hier_v9ifd seed 0 (winner s0@1000)
#   4. fk_d_s1  fruit to fruit seed 1 (winner s1@3000)
R88="$HOME/agri_ws/experiment_results/env6-R88"
R="$HOME/agri_ws/experiment_results/env6-R124"
D="$R/supervise"; H="$D/handoff"
mkdir -p "$H"
LOG="$D/chain_fk_r124.log"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
REPO="$HOME/agri_ws/src/orange_rl"; PKG="$REPO/orange_rl"
INST="$HOME/agri_ws/install/orange_rl/lib/python3.10/site-packages/orange_rl"
EV="$PKG/run_hier_eval_only.py"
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
launch() { local name=$1 json=$2 out=$3; shift 3
  if done_ok "$name"; then say "skip $name (already finished)"; return 0; fi
  sleep 120
  if busy; then stop "another simulator/supervisor is running before $name"; fi
  if ! stale; then stop "source differs from install before $name"; fi
  say "START $name: $SUP $name python3 $*"; "$SUP" "$name" python3 "$@"; local rc=$?; say "END $name: supervise exit code $rc"
  [ $rc -eq 0 ] && cp "$json" "$out" && say "saved $(basename "$out")"; return $rc; }
say "chain started (pid $$)"
grep -q '^ENV_REVISION = "6-R124"' "$INST/env_revision.py" || stop "installed ENV_REVISION is not 6-R124"
git -C "$REPO" diff --quiet HEAD -- orange_rl/ offline_checks/ || stop "orange_rl/ or offline_checks/ has uncommitted changes"
gate r124_applied
# link the 6-R88 policies (stamps stay 6-R88; --policies-from accepts them for EVALUATION only)
for f in lowlevel_v4_lambda0.0_seed0_selected lowlevel_v4d_ft_lambda0.0_seed0_selected; do
  for x in .zip _meta.json; do [ -e "$R/$f$x" ] || ln -s "$R88/$f$x" "$R/$f$x"; done
done
for p in hier_v9if hier_v9ifd; do
  for f in "$R88"/${p}_seed[01].zip "$R88"/${p}_seed[01]_env.json "$R88"/${p}_seed[01]_bestreward.txt \
           "$R88"/${p}_final_seed[01].zip "$R88"/results_${p}.csv; do
    [ -e "$f" ] && { [ -e "$R/$(basename "$f")" ] || ln -s "$f" "$R/$(basename "$f")"; }
  done
done
for s in hier_v9if_snap_seed0_step3000 hier_v9if_snap_seed1_step4000 hier_v9ifd_snap_seed0_step1000 hier_v9ifd_snap_seed1_step3000; do
  [ -e "$R/$s.zip" ] || ln -s "$R88/$s.zip" "$R/$s.zip"
done
say "6-R88 policies linked (evaluation only): $(ls "$R" | grep -cE '^(hier_v9|lowlevel_v4|results_hier)')"
JB="$R/eval_v6/eval_curves_v6.json"; JD="$R/eval_v6_direct_llv4d_ft/eval_curves_v6_direct_llv4d_ft.json"
LLD="$R/lowlevel_v4d_ft_lambda0.0_seed0_selected"
launch fk_b_s0 "$JB" "${JB%.json}_seed0.json" "$EV" --models hier_v9if --seeds 0 --snapshots --snapshot-steps 3000 --policies-from 6-R88 || stop "fk_b_s0 failed"; gate fk_b_s0
launch fk_b_s1 "$JB" "${JB%.json}_seed1.json" "$EV" --models hier_v9if --seeds 1 --snapshots --snapshot-steps 4000 --policies-from 6-R88 || stop "fk_b_s1 failed"; gate fk_b_s1
launch fk_d_s0 "$JD" "${JD%.json}_seed0.json" "$EV" --direct --low-level "$LLD" --models hier_v9ifd --seeds 0 --snapshots --snapshot-steps 1000 --policies-from 6-R88 || stop "fk_d_s0 failed"; gate fk_d_s0
launch fk_d_s1 "$JD" "${JD%.json}_seed1.json" "$EV" --direct --low-level "$LLD" --models hier_v9ifd --seeds 1 --snapshots --snapshot-steps 3000 --policies-from 6-R88 || stop "fk_d_s1 failed"
say "chain_fk_r124 done (both cycles, rules + headline learned, 6-R124)"
