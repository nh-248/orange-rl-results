#!/bin/bash
# Seed 1 of V6 + V7, both cycles, [full knowledge] (user, 2026-11-23: "yes on 1" = reorder: seed 1 now,
# then the camera block, then E11 / V6b). SAME commands and flags as chain_n8 (seed 0), with --seeds 1;
# the V5 demos (demos_nearest_v9[d].npz) and the rules' records are reused. Basket first.
#   1. train_v9if_s1   --imitation --free-finetune --seeds 1 --steps 5000 (+ R55 extend rule -> _ext to 10,000)
#   2. eval_v9if_s1    run_hier_eval_only.py --models hier_v9if --seeds 1 --snapshots --snapshot-steps 2500
#   3-4. the same for fruit to fruit (hier_v9ifd, --direct --low-level <fine-tuned selector> on every step)
# The evaluator rewrites eval_curves*.json with only the current run's learned arms, so seed 0's files
# (R106 / R107) are copied to *_seed0.json before each evaluation. Any failure stops the chain.
D="$HOME/agri_ws/experiment_results/env6-R88/supervise"; R="$HOME/agri_ws/experiment_results/env6-R88"
LOG="$D/chain_n9_r88.log"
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
  python3 "$PKG/extend_check.py" --prefix "$pre" --seed 1 >> "$LOG" 2>&1 || stop "extend_check failed for $pre"
  if tail -n 3 "$LOG" | grep -q "DECISION: EXTEND"; then
    say "extend rule: EXTEND $pre seed 1 to 10,000 decisions"
    launch "$name" "$TR" "$@" --imitation --free-finetune --seeds 1 --extend --steps 10000 || stop "$name failed"
  else say "extend rule: STOP at 5,000 for $pre seed 1"; fi; }
backup() {  # $1 eval folder, $2 curves file stem
  local src="$R/$1/$2.json" dst="$R/$1/$2_seed0.json"
  [ -f "$src" ] || stop "missing $src"
  [ -f "$dst" ] || cp -p "$src" "$dst" || stop "backup of $src failed"
  say "seed-0 curves kept as $dst"; }
say "chain started (pid $$)"
F="$INST/run_hier_experiments.py"
grep -q "^TIME_BUDGET_S = 106.0 " "$F" && grep -q "^RHO_FRUIT_PER_H = 170.2 " "$F" && grep -q "^TIME_CAP_S = 399 " "$F" \
  && grep -q "^TIME_BUDGET_S_DIRECT = 73.0 " "$F" && grep -q "^RHO_FRUIT_PER_H_DIRECT = 203.2 " "$F" \
  && grep -q "^TIME_CAP_S_DIRECT = 232 " "$F" || stop "installed trainer settings are not the 6-R88 values (R92 / R98)"
git -C "$REPO" diff --quiet HEAD -- orange_rl/ || stop "orange_rl/ has uncommitted changes"
[ -f "$FT_LL.zip" ] && [ -f "${FT_LL}_meta.json" ] || stop "fine-tuned fruit-to-fruit selector missing"
[ -f "$R/lowlevel_v4_lambda0.0_seed0_selected.zip" ] || stop "basket selector missing"
[ -f "$R/demos_nearest_v9.npz" ] && [ -f "$R/demos_nearest_v9d.npz" ] || stop "V5 demos missing"
compgen -G "$R/hier_v9if*seed1*" > /dev/null && stop "seed-1 models already exist; not overwriting"
say "settings check PASS ($(git -C "$REPO" log --oneline -1))"
launch train_v9if_s1 "$TR" --imitation --free-finetune --seeds 1 --steps 5000 || stop "V6 basket seed 1 training failed"
extend hier_v9if train_v9if_s1_ext
backup eval_v6 eval_curves_v6
launch eval_v9if_s1  "$EV" --models hier_v9if --seeds 1 --snapshots --snapshot-steps 2500 || stop "V7 basket seed 1 evaluation failed"
launch train_v9ifd_s1 "$TR" --direct --low-level "$FT_LL" --imitation --free-finetune --seeds 1 --steps 5000 || stop "V6 fruit-to-fruit seed 1 training failed"
extend hier_v9ifd train_v9ifd_s1_ext --direct --low-level "$FT_LL"
backup eval_v6_direct_llv4d_ft eval_curves_v6_direct_llv4d_ft
launch eval_v9ifd_s1 "$EV" --direct --low-level "$FT_LL" --models hier_v9ifd --seeds 1 --snapshots --snapshot-steps 2500 || stop "V7 fruit-to-fruit seed 1 evaluation failed"
say "chain done (seed 1: V6 + extend rule, V7; both cycles, full knowledge)"
