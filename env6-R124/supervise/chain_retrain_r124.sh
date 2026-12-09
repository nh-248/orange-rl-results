#!/bin/bash
# R132 RETRAIN (user 2026-12-01: "Yes, confirm"; names hier_v10if / hier_v10ifd; the 6-R88 pose selectors as FROZEN low
# levels, "agree with you go ahead"; ROBUSTNESS_PLAN "RETRAIN PLAN (R132)"). [full knowledge], revision 6-R124, both cycles,
# seeds 0 + 1, the 6-R88 recipe unchanged (RUNS.log: --collect-demos 150; --imitation --free-finetune --seeds S --steps 5000;
# R55 extend rule -> --extend --steps 10000), the trainer settings of R92 / R98 unchanged (the 6-R124 rules are within noise
# of 6-R88, R125 / R128). RE-ORDERED (user 2026-12-01): starts only after the WHOLE CAMERA PROGRAMME (gate 1, the camera
# training and its evaluations); handoff/retrain_start.ok is written by hand then, never by chain_cam1_r124.
# Every result is LOGGED before the next item (handoff/<step>.ok). Re-running resumes (finished steps skipped).
#   0. apply r132_retrain_prereq.patch (sha guard, dry run, ONE build, the FULL suite; failure -> reversed, STOP; one commit)
#      + REVISION GUARD (agri-ws-e1 review): installed ENV_REVISION must be 6-R124 with FULL_KNOWLEDGE_SAME_AS = (); the frozen
#        allowance and the reused rule records assume 6-R124. Moved -> STOP, the user decides.
#   1. demos_v10 / demos_v10d          nearest-first demonstrations, 150 training trees
#   1b. smoke_hl_v10 / smoke_hld_v10   --imitation --free-finetune --smoke (60 decisions, 3 trees; R105 recipe), with the R132
#       flags, on the v10 demos; then smokeev_hl_v10 / smokeev_hld_v10: the evaluator on the smoke model (--smoke, 3 trees per
#       arm, --policies-from 6-R88), so the frozen-selector + stamp path is exercised end to end before ~4 days of training.
#       (--smoke names the model hier_smoke<letters>, so the v10 NAMING is tested by check_retrain_prereq, not here.)
#   2. train_v10if_s0 (+ext), train_v10if_s1 (+ext), train_v10ifd_s0 (+ext), train_v10ifd_s1 (+ext)
#   3. sel_v10if / sel_v10ifd          R111 selection-tree scoring (trees 9200-9229), snapshots on the 1,000 grid
#   4. val_v10if_s0/s1, val_v10ifd_s0/s1   V7w: winners (handoff/winners.env, written after 3 is logged) + end + save-best
#                                          on the validation trees, beside the 6-R124 rules (records reused)
R="$HOME/agri_ws/experiment_results/env6-R124"; D="$R/supervise"; H="$D/handoff"
LOG="$D/chain_retrain_r124.log"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
REPO="$HOME/agri_ws/src/orange_rl"; PKG="$REPO/orange_rl"
INST="$HOME/agri_ws/install/orange_rl/lib/python3.10/site-packages/orange_rl"
TR="$PKG/run_hier_experiments.py"; EV="$PKG/run_hier_eval_only.py"
LLD="$R/lowlevel_v4d_ft_lambda0.0_seed0_selected"
PATCH="$D/r132_retrain_prereq.patch"; PATCH_SHA="31d629b2d2350553"
G=(--model-gen 10 --ll-frozen-from 6-R88)                  # training / demos
E=(--policies-from 6-R88)                                   # evaluation (the 6-R88 selectors)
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
extend() {   # $1 prefix, $2 seed, $3 run name, then the cycle flags
  local pre=$1 s=$2 name=$3; shift 3
  if done_ok "$name" || grep -q "extend rule: STOP at 5,000 for $pre seed $s" "$LOG"; then return 0; fi
  python3 "$PKG/extend_check.py" --prefix "$pre" --seed "$s" >> "$LOG" 2>&1 || stop "extend_check failed for $pre seed $s"
  if tail -n 3 "$LOG" | grep -q "DECISION: EXTEND"; then
    say "extend rule: EXTEND $pre seed $s to 10,000 decisions"
    launch "$name" "$TR" "$@" "${G[@]}" --imitation --free-finetune --seeds "$s" --extend --steps 10000 || stop "$name failed"
  else say "extend rule: STOP at 5,000 for $pre seed $s"; fi; }
say "chain started (pid $$)"
gate retrain_start
revguard() {
  grep -q '^ENV_REVISION = "6-R124"' "$INST/env_revision.py" || stop "installed ENV_REVISION is not 6-R124 (the user decides)"
  grep -q '^FULL_KNOWLEDGE_SAME_AS = ()' "$INST/env_revision.py" || stop "FULL_KNOWLEDGE_SAME_AS is not () (the user decides)"; }
revguard
# 0. the prerequisites patch (no revision bump: a naming option and a training allowance, no environment change)
if ! grep -q "FROZEN_LL_VALID_FROM" "$PKG/env_revision.py"; then
  busy && stop "a simulator/supervisor is running"
  git -C "$REPO" diff --quiet HEAD -- orange_rl/ offline_checks/ || stop "uncommitted changes in orange_rl/ or offline_checks/"
  [ "$(sha256sum "$PATCH" | cut -c1-16)" = "$PATCH_SHA" ] || stop "patch checksum changed"
  (cd "$REPO" && patch -p0 --dry-run < "$PATCH" >> "$LOG" 2>&1) || stop "dry run failed"
  (cd "$REPO" && patch -p0 --no-backup-if-mismatch < "$PATCH" >> "$LOG" 2>&1) || stop "apply failed"
  rev() { (cd "$REPO" && patch -p0 -R --no-backup-if-mismatch < "$PATCH" >> "$LOG" 2>&1); (cd "$HOME/agri_ws" && colcon build --packages-select orange_rl >> "$LOG" 2>&1); stop "$1 (patch reversed, rebuilt)"; }
  (cd "$HOME/agri_ws" && colcon build --packages-select orange_rl >> "$LOG" 2>&1) || rev "colcon build failed"
  stale || rev "install differs from source"
  FAIL=0
  for c in "$REPO"/offline_checks/check_*.py; do
    out=$(cd "$REPO" && timeout 900 python3 "$c" 2>&1) || { FAIL=$((FAIL+1)); say "CHECK FAIL $(basename "$c")"; echo "$out" | tail -n 15 >> "$LOG"; }
  done
  (cd "$REPO" && timeout 900 bash offline_checks/check_supervise.sh >> "$LOG" 2>&1) || { FAIL=$((FAIL+1)); say "CHECK FAIL check_supervise.sh"; }
  [ $FAIL -eq 0 ] || rev "$FAIL offline check(s) failed"
  FILES=$(grep "^+++ " "$PATCH" | awk '{print $2}' | sort -u | tr '\n' ' ')
  git -C "$REPO" add -- $FILES && git -C "$REPO" commit -q -m "R132 retrain prerequisites: --model-gen 10 (hier_v10*) + --ll-frozen-from 6-R88 (frozen 6-R88 pose selectors in training) (agri-ws-17, reviewed by agri-ws-e1; user 2026-12-01)

Patch env6-R124/supervise/r132_retrain_prereq.patch sha256 $PATCH_SHA...; full offline suite PASS; rebuilt. No environment change (ENV_REVISION stays 6-R124).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $FILES || stop "commit failed"
  say "prerequisites applied: $(git -C "$REPO" log --oneline -1)"
fi
# 1. demonstrations
launch demos_v10  "$TR" "${G[@]}" --collect-demos 150 || stop "demos_v10 failed"
launch demos_v10d "$TR" --direct --low-level "$LLD" "${G[@]}" --collect-demos 150 || stop "demos_v10d failed"; gate demos_v10
# 1b. smokes (training + evaluator) with the R132 flags
revguard
launch smoke_hl_v10    "$TR" "${G[@]}" --imitation --free-finetune --smoke || stop "basket smoke failed"
launch smokeev_hl_v10  "$EV" --smoke --arms nearest,learned --models hier_smokeif --seeds 0 "${E[@]}" || stop "basket smoke evaluation failed"
launch smoke_hld_v10   "$TR" --direct --low-level "$LLD" "${G[@]}" --imitation --free-finetune --smoke || stop "fruit-to-fruit smoke failed"
launch smokeev_hld_v10 "$EV" --smoke --direct --low-level "$LLD" --arms nearest,learned --models hier_smokeifd --seeds 0 "${E[@]}" || stop "fruit-to-fruit smoke evaluation failed"
gate smoke_v10
# 2. training (seed by seed, cycle by cycle; the extend rule after each)
for s in 0 1; do
  launch train_v10if_s$s "$TR" "${G[@]}" --imitation --free-finetune --seeds $s --steps 5000 || stop "train_v10if_s$s failed"
  extend hier_v10if $s train_v10if_s${s}_ext; gate train_v10if_s$s
done
for s in 0 1; do
  launch train_v10ifd_s$s "$TR" --direct --low-level "$LLD" "${G[@]}" --imitation --free-finetune --seeds $s --steps 5000 || stop "train_v10ifd_s$s failed"
  extend hier_v10ifd $s train_v10ifd_s${s}_ext --direct --low-level "$LLD"; gate train_v10ifd_s$s
done
# 3. selection-tree scoring (R111); the grid reaches 10,000 for an extended seed (absent steps are skipped)
GRID=1000,2000,3000,4000,5000,6000,7000,8000,9000,10000
launch sel_v10if  "$EV" --selection-trees --arms nearest,learned --models hier_v10if --seeds 0,1 --snapshots --snapshot-steps $GRID "${E[@]}" || stop "sel_v10if failed"
launch sel_v10ifd "$EV" --direct --low-level "$LLD" --selection-trees --arms nearest,learned --models hier_v10ifd --seeds 0,1 --snapshots --snapshot-steps $GRID "${E[@]}" || stop "sel_v10ifd failed"
gate sel_v10
# 4. validation (V7w): the winners from handoff/winners.env (W_B0 W_B1 W_D0 W_D1 = decision counts), written after 3 is logged
[ -f "$H/winners.env" ] || stop "handoff/winners.env missing"
source "$H/winners.env"
launch val_v10if_s0  "$EV" --models hier_v10if --seeds 0 --snapshots --snapshot-steps "$W_B0" "${E[@]}" || stop "val_v10if_s0 failed"
cp "$R/eval_v6/eval_curves_v6.json" "$R/eval_v6/eval_curves_v6_v10_seed0.json"
launch val_v10if_s1  "$EV" --models hier_v10if --seeds 1 --snapshots --snapshot-steps "$W_B1" "${E[@]}" || stop "val_v10if_s1 failed"
cp "$R/eval_v6/eval_curves_v6.json" "$R/eval_v6/eval_curves_v6_v10_seed1.json"
launch val_v10ifd_s0 "$EV" --direct --low-level "$LLD" --models hier_v10ifd --seeds 0 --snapshots --snapshot-steps "$W_D0" "${E[@]}" || stop "val_v10ifd_s0 failed"
cp "$R/eval_v6_direct_llv4d_ft/eval_curves_v6_direct_llv4d_ft.json" "$R/eval_v6_direct_llv4d_ft/eval_curves_v6_direct_llv4d_ft_v10_seed0.json"
launch val_v10ifd_s1 "$EV" --direct --low-level "$LLD" --models hier_v10ifd --seeds 1 --snapshots --snapshot-steps "$W_D1" "${E[@]}" || stop "val_v10ifd_s1 failed"
cp "$R/eval_v6_direct_llv4d_ft/eval_curves_v6_direct_llv4d_ft.json" "$R/eval_v6_direct_llv4d_ft/eval_curves_v6_direct_llv4d_ft_v10_seed1.json"
say "chain_retrain_r124 done (R132: demos, training, selection, validation; both cycles, seeds 0 + 1)"
