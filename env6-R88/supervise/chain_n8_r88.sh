#!/bin/bash
# Full-knowledge high level in 6-R88 (user, 2026-11-19: "lets finish all full-knowledge runs before the
# camera runs"; "yes" to smoke -> V5 -> V6 -> V7 as one chain). [full knowledge] only.
# Pose choice: the learned full-knowledge selectors (lowlevel_v4 basket; lowlevel_v4d_ft fruit to fruit,
# passed with --low-level on EVERY fruit-to-fruit step); they also supply the sequencer's forecast (R53).
# Order (basket first, so its V7 lands first):
#   1. V5  demos_v9  / demos_v9d          --collect-demos 150 (nearest-first demonstrations)
#   2.     smoke_hl_r88 / smoke_hld_r88   --imitation --free-finetune --smoke (60 decisions, 3 trees)
#   3. V6  train_v9if_s0                  --imitation --free-finetune --seeds 0 --steps 5000
#          EXTEND RULE (pre-set, R55): extend_check.py says EXTEND -> train_v9if_s0_ext (--extend --steps 10000)
#   4. V7  eval_v9if_s0                   run_hier_eval_only.py --models hier_v9if --seeds 0 --snapshots --snapshot-steps 2500
#   5-6.   the same for fruit to fruit (hier_v9ifd)
# Any failure stops the chain. Seed 1, E11, V6b follow in a later chain (E11 / V6b need code).
D="$HOME/agri_ws/experiment_results/env6-R88/supervise"; R="$HOME/agri_ws/experiment_results/env6-R88"
LOG="$D/chain_n8_r88.log"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
REPO="$HOME/agri_ws/src/orange_rl"; PKG="$REPO/orange_rl"
INST="$HOME/agri_ws/install/orange_rl/lib/python3.10/site-packages/orange_rl"
FT_LL="$R/lowlevel_v4d_ft_lambda0.0_seed0_selected"
TR="$PKG/run_hier_experiments.py"; EV="$PKG/run_hier_eval_only.py"
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
cd "$HOME/agri_ws" || exit 1
source /opt/ros/iron/setup.bash
source install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$HOME/cyclonedds_lo.xml"
busy() { pgrep -f "^(/usr/bin/|/bin/)?bash [^ ]*scripts/supervise\.sh " > /dev/null || pgrep -x gzserver > /dev/null; }
stale() { local d=0
  for f in "$PKG"/*.py; do
    cmp -s "$f" "$INST/$(basename "$f")" || { say "stale install: $(basename "$f")"; d=1; }
  done; return $d; }
stop() { say "STOP: $*"; exit 1; }
launch() { local name=$1; shift; sleep 120
  if busy; then stop "another simulator/supervisor is running before $name"; fi
  if ! stale; then stop "source differs from install before $name"; fi
  say "START $name: $SUP $name python3 $*"; "$SUP" "$name" python3 "$@"; local rc=$?; say "END $name: supervise exit code $rc"; return $rc; }
extend() {   # $1 prefix, $2 run name, then the training flags
  local pre=$1 name=$2; shift 2
  python3 "$PKG/extend_check.py" --prefix "$pre" --seed 0 >> "$LOG" 2>&1 || stop "extend_check failed for $pre"
  if tail -n 3 "$LOG" | grep -q "DECISION: EXTEND"; then
    say "extend rule: EXTEND $pre to 10,000 decisions"
    launch "$name" "$TR" "$@" --imitation --free-finetune --seeds 0 --extend --steps 10000 || stop "$name failed"
  else say "extend rule: STOP at 5,000 for $pre"; fi; }
say "chain started (pid $$)"
F="$INST/run_hier_experiments.py"
grep -q "^TIME_BUDGET_S = 106.0 " "$F" && grep -q "^RHO_FRUIT_PER_H = 170.2 " "$F" && grep -q "^TIME_CAP_S = 399 " "$F" \
  && grep -q "^TIME_BUDGET_S_DIRECT = 73.0 " "$F" && grep -q "^RHO_FRUIT_PER_H_DIRECT = 203.2 " "$F" \
  && grep -q "^TIME_CAP_S_DIRECT = 232 " "$F" || stop "installed trainer settings are not the 6-R88 values (R92 / R98)"
git -C "$REPO" diff --quiet HEAD -- orange_rl/ || stop "orange_rl/ has uncommitted changes"
[ -f "$FT_LL.zip" ] && [ -f "${FT_LL}_meta.json" ] || stop "fine-tuned fruit-to-fruit selector missing"
[ -f "$R/lowlevel_v4_lambda0.0_seed0_selected.zip" ] || stop "basket selector missing"
{ compgen -G "$R/demos_nearest_v9*.npz" || compgen -G "$R/hier_v9if*"; } > /dev/null && stop "6-R88 demos or models already exist; not overwriting"
say "settings check PASS ($(git -C "$REPO" log --oneline -1))"
launch demos_v9      "$TR" --collect-demos 150 || stop "V5 basket demos failed"
launch demos_v9d     "$TR" --direct --low-level "$FT_LL" --collect-demos 150 || stop "V5 fruit-to-fruit demos failed"
launch smoke_hl_r88  "$TR" --imitation --free-finetune --smoke || stop "basket sequencer smoke failed"
launch smoke_hld_r88 "$TR" --direct --low-level "$FT_LL" --imitation --free-finetune --smoke || stop "fruit-to-fruit sequencer smoke failed"
launch train_v9if_s0 "$TR" --imitation --free-finetune --seeds 0 --steps 5000 || stop "V6 basket training failed"
extend hier_v9if train_v9if_s0_ext
launch eval_v9if_s0  "$EV" --models hier_v9if --seeds 0 --snapshots --snapshot-steps 2500 || stop "V7 basket evaluation failed"
launch train_v9ifd_s0 "$TR" --direct --low-level "$FT_LL" --imitation --free-finetune --seeds 0 --steps 5000 || stop "V6 fruit-to-fruit training failed"
extend hier_v9ifd train_v9ifd_s0_ext --direct --low-level "$FT_LL"
launch eval_v9ifd_s0 "$EV" --direct --low-level "$FT_LL" --models hier_v9ifd --seeds 0 --snapshots --snapshot-steps 2500 || stop "V7 fruit-to-fruit evaluation failed"
say "chain done (V5, smokes, V6 + extend rule, V7; both cycles, full knowledge)"
