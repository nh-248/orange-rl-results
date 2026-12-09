#!/bin/bash
# R95 fine-tune + re-runs in 6-R88 after V4 (user, 2026-11-17: "agree with option 1, lets fine-tune"
# (in agri-ws-e1), confirmed here: "Fine-tune + V2 + S1"). Waits for chain_n4_r88.sh (pid 812687). Then,
# only if it ended with "chain done" and nothing else holds the simulator:
#   1. applies ft_ll4d.patch (run_fulltree_diagnostic.py --finetune-from / --rho-fixed), runs its offline
#      check, commits the file, rebuilds, checks src == install;
#   2. train_ll4d_ft_s0: 1,000 primitives from lowlevel_v4d_..._selected, rho fixed at 207.3 (V2's best
#      rule), then the usual evaluation + best-vs-final selection -> lowlevel_v4d_ft_lambda0.0_seed0_selected;
#   3. rules_v6d_llft: V2 re-run with the fine-tuned selector (run_hier_eval_only.py --direct --low-level ...);
#   4. rules_v6d_nocarrydown_llft: S1 re-run (nearest + quickest) with it.
# V3 is NOT queued: it waits for the reading of the re-run (user's go).
D="$HOME/agri_ws/experiment_results/env6-R88/supervise"; R="$HOME/agri_ws/experiment_results/env6-R88"
LOG="$D/chain_n5_r88.log"; N4LOG="$D/chain_n4_r88.log"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
REPO="$HOME/agri_ws/src/orange_rl"; PKG="$REPO/orange_rl"
SRC_LL="$R/lowlevel_v4d_lambda0.0_seed0_selected"; FT_LL="$R/lowlevel_v4d_ft_lambda0.0_seed0_selected"
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
cd "$HOME/agri_ws" || exit 1
source /opt/ros/iron/setup.bash
source install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$HOME/cyclonedds_lo.xml"
busy() { pgrep -f "^(/usr/bin/|/bin/)?bash [^ ]*scripts/supervise\.sh " > /dev/null || pgrep -x gzserver > /dev/null; }
stale() { local d=0
  for f in "$PKG"/*.py; do
    cmp -s "$f" "$HOME/agri_ws/install/orange_rl/lib/python3.10/site-packages/orange_rl/$(basename "$f")" || { say "stale install: $(basename "$f")"; d=1; }
  done; return $d; }
stop() { say "STOP: $*"; exit 1; }
launch() { local name=$1; shift; sleep 120
  if busy; then stop "another simulator/supervisor is running before $name"; fi
  if ! stale; then stop "source differs from install before $name"; fi
  say "START $name: $SUP $name python3 $*"; "$SUP" "$name" python3 "$@"; local rc=$?; say "END $name: supervise exit code $rc"; return $rc; }
say "chain started (pid $$); waiting for chain_n4_r88 (pid 812687)"
while kill -0 812687 2>/dev/null; do sleep 60; done
say "chain_n4_r88 ended"
grep -q "chain done" "$N4LOG" || stop "chain_n4_r88 did not finish (see its log); nothing patched or launched"
[ -f "$SRC_LL.zip" ] && [ -f "${SRC_LL}_meta.json" ] || stop "source selector $SRC_LL(.zip/_meta.json) missing"
sleep 120
if busy; then stop "a simulator/supervisor is still running; nothing patched"; fi
cd "$REPO" || stop "no repo"
patch -p0 --dry-run < "$D/ft_ll4d.patch" >> "$LOG" 2>&1 || stop "the fine-tune patch does not apply cleanly"
patch -p0 < "$D/ft_ll4d.patch" >> "$LOG" 2>&1 || stop "patch failed"
say "fine-tune patch applied"
for c in check_ll_finetune.py check_no_carry_down.py; do
  if ! python3 "$REPO/offline_checks/$c" >> "$LOG" 2>&1; then
    patch -p0 -R < "$D/ft_ll4d.patch" >> "$LOG" 2>&1; stop "offline check $c FAILED; patch reverted"
  fi
done
say "offline checks ALL PASS"
git -C "$REPO" commit -q -m "run_fulltree_diagnostic.py --finetune-from / --rho-fixed: the rho check's fine-tune (R95)

Starts from a trained pose selector, trains --finetune-steps (1,000) primitives with rho fixed,
exploration kept at its final 0.05, fresh replay buffer, own names (<prefix>_ft_*), then the usual
evaluation and best-vs-final selection. Without the flags nothing changes. check_ll_finetune.py
ALL PASS. Applied by chain_n5_r88.sh after V4.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- orange_rl/run_fulltree_diagnostic.py >> "$LOG" 2>&1 \
  || stop "git commit of the fine-tune patch failed (patch applied, not built)"
say "fine-tune patch committed: $(git -C "$REPO" log --oneline -1)"
cd "$HOME/agri_ws" || exit 1
colcon build --packages-select orange_rl >> "$LOG" 2>&1 || stop "colcon build failed"
stale || stop "install still differs from src after the build"
say "rebuilt; src == install"
launch train_ll4d_ft_s0 "$PKG/run_fulltree_diagnostic.py" --direct --seeds 0 --finetune-from "$SRC_LL.zip" --rho-fixed 207.3 \
  || stop "train_ll4d_ft_s0 failed; re-runs not started"
[ -f "$FT_LL.zip" ] && [ -f "${FT_LL}_meta.json" ] || stop "fine-tuned selector $FT_LL(.zip/_meta.json) not written"
say "fine-tuned selector written: $(python3 -c "import json; m=json.load(open('${FT_LL}_meta.json')); print(m.get('selected_from'), m.get('rho_fruit_per_h'), m.get('fruit_per_hour_validation'))")"
launch rules_v6d_llft "$PKG/run_hier_eval_only.py" --direct --low-level "$FT_LL" || stop "rules_v6d_llft failed; S1 re-run not started"
launch rules_v6d_nocarrydown_llft "$PKG/run_hier_eval_only.py" --direct --no-carry-down --arms nearest,quickest --low-level "$FT_LL" \
  || stop "rules_v6d_nocarrydown_llft failed"
say "chain done (fine-tune + V2 + S1 re-runs; V3 waits for the user)"
