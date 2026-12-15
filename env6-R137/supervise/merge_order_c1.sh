#!/bin/bash
# POST-CHAIN QUEUE steps 3-6 (user 2026-12-09: "you have the permission for all this"): merge branch order-c1 (count fix,
# forecast switch + log + scorer, C1 order trainer / evaluator wrappers, γ cost discount, F-CF; agri-ws-17, reviewed by
# agri-ws-54) into src. Commit-first, build + full suite, reset --keep rollback on any failure, STOP.
# Then the smokes (each a hard gate):
#   smoke2_o1e_b / _d   run_order_contact_eval.py --smoke --arms nearest, shortest poses, the C1 END selector forecasting,
#                      --forecast rule; then forecast_check.py on it (forecast log present, rule-pose match reported)
#   smoke2_o1demo_b     train_order_contact.py --collect-demos 2 --smoke (C1 demonstrations: picked - cost, contact_cost)
#   smoke2_o1tr_b       train_order_contact.py --imitation --free-finetune --smoke (count network, rule forecast)
#   smoke2_fcfdet_b     run_fcf_eval.py --determinism 3 (the determinism smoke; read: same state after reset / decisions)
# ENV_REVISION stays 6-R137 (new files + appended classes only). (Derived from merge_wrist_w2.sh.)
R="$HOME/agri_ws/experiment_results/env6-R137"; D="$R/supervise"; LOG="$D/merge_order_c1.log"
REPO="$HOME/agri_ws/src/orange_rl"; PKG="$REPO/orange_rl"
INST="$HOME/agri_ws/install/orange_rl/lib/python3.10/site-packages/orange_rl"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
BR="order-c1"; HEAD_W=$(git -C "$REPO" rev-parse "$BR")
ALLOWED="offline_checks/check_legacy.py offline_checks/check_order_c1.py offline_checks/check_set_count.py orange_rl/forecast_check.py orange_rl/order_c1_env.py orange_rl/run_fcf_eval.py orange_rl/run_order_contact_eval.py orange_rl/set_policy.py orange_rl/train_order_contact.py "
CB="$R/lowlevel_v4pt_contact_lambda0.0_seed0_final"; CD="$R/lowlevel_v4dpt_contact_lambda0.0_seed0_final"
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
stop() { say "STOP: $*"; exit 1; }
cd "$HOME/agri_ws" || exit 1
source /opt/ros/iron/setup.bash; source install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$HOME/cyclonedds_lo.xml"
pgrep -x gzserver > /dev/null && stop "a simulator is running"
pgrep -f "^(/usr/bin/|/bin/)?bash [^ ]*(chain|merge)_[a-z0-9_]+\.sh" | grep -v "^$$\$" > /dev/null && stop "a chain / merge script is running"
git -C "$REPO" diff --quiet HEAD -- orange_rl/ offline_checks/ config/ urdf/ package.xml setup.py || stop "uncommitted changes"
PRE=$(git -C "$REPO" rev-parse HEAD)
if ! git -C "$REPO" merge-base --is-ancestor "$HEAD_W" HEAD; then
  [ "$(git -C "$REPO" diff --name-only "$(git -C "$REPO" merge-base HEAD "$HEAD_W")" "$HEAD_W" | sort | tr '\n' ' ')" = "$ALLOWED" ] \
    || stop "the branch touches files outside the reviewed list"
  git -C "$REPO" merge --no-ff --no-commit "$HEAD_W" >> "$LOG" 2>&1 || { git -C "$REPO" merge --abort; stop "merge failed"; }
  git -C "$REPO" commit -q -m "Merge branch order-c1 ($(git -C "$REPO" rev-parse --short "$HEAD_W")): the camera order learner under C1 (agri-ws-17, reviewed by agri-ws-54; user 2026-12-09)

Count fix (SetQNetworkCount, appended), forecast switch best / rule (a') / off + passive forecast log (order_c1_env.py, new
class), forecast_check.py, train_order_contact.py / run_order_contact_eval.py (wrappers: shortest executes, the C1 END
selector forecasts; rho / cap / leaving rule from the C1 rules runs; C1 demonstrations), the γ cost discount, F-CF
(run_fcf_eval.py). Shared files unchanged; ENV_REVISION stays 6-R137. Committed before the suite.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" || { git -C "$REPO" merge --abort; stop "commit failed"; }
  say "merge committed (suite next): $(git -C "$REPO" log --oneline -1)"
  undo() { git -C "$REPO" reset --keep "$PRE" >> "$LOG" 2>&1; (cd "$HOME/agri_ws" && colcon build --packages-select orange_rl >> "$LOG" 2>&1)
           stop "$1 (merge commit rolled back with reset --keep to $PRE, rebuilt)"; }
  (cd "$HOME/agri_ws" && colcon build --packages-select orange_rl >> "$LOG" 2>&1) || undo "colcon build failed"
  for f in "$PKG"/*.py; do cmp -s "$f" "$INST/$(basename "$f")" || undo "install differs: $(basename "$f")"; done
  BASE="$D/.head_wt_o1"; rm -rf "$BASE"; git -C "$REPO" worktree prune; git -C "$REPO" worktree add -q --detach "$BASE" "$PRE"
  FAIL=0
  for c in "$REPO"/offline_checks/check_*.py; do
    (cd "$REPO" && timeout 900 python3 "$c" > /dev/null 2>&1) && continue
    out=$(cd "$REPO" && timeout 900 python3 "$c" 2>&1) && { say "retry PASS $(basename "$c")"; continue; }
    b="$BASE/offline_checks/$(basename "$c")"
    if [ -f "$b" ] && ! grep -q "/home/eue/agri_ws/src" "$c" && \
       ! (cd "$BASE" && PYTHONPATH="$BASE:$PYTHONPATH" timeout 900 python3 "$b" > /dev/null 2>&1); then
      say "PRE-EXISTING FAIL $(basename "$c") (fails on the pre-merge HEAD too; no hard-coded src path)"; echo "$out" | tail -n 5 >> "$LOG"; continue; fi
    FAIL=$((FAIL+1)); say "CHECK FAIL $(basename "$c")"; { echo "$out" | grep -E "^FAIL|Error|Traceback" | head -n 10; echo "$out" | tail -n 5; } >> "$LOG"
  done
  git -C "$REPO" worktree remove --force "$BASE" >> "$LOG" 2>&1
  (cd "$REPO" && timeout 900 bash offline_checks/check_supervise.sh >> "$LOG" 2>&1) || { FAIL=$((FAIL+1)); say "CHECK FAIL check_supervise.sh"; }
  [ $FAIL -eq 0 ] || undo "$FAIL offline check(s) failed"
  say "merged and suite PASS: $(git -C "$REPO" log --oneline -1)"
fi
done_ok() { grep -qE "END $1: supervise exit code 0" "$LOG"; }
smoke() { local name=$1; shift
  done_ok "$name" && { say "skip $name"; return 0; }
  sleep 60
  say "START $name: $SUP $name python3 $*"; "$SUP" "$name" python3 "$@"; local rc=$?; say "END $name: supervise exit code $rc"
  [ $rc -eq 0 ] || stop "$name failed"
  grep -q Traceback "$D/$name/job.log" && stop "$name: Traceback"; return 0; }
for s in b d; do
  if [ $s = b ]; then CY=(--perception); LL="$CB"; else CY=(--perception --direct); LL="$CD"; fi
  smoke smoke2_o1e_$s "$PKG/run_order_contact_eval.py" "${CY[@]}" --smoke --arms nearest --pose-rule shortest --low-level "$LL" --forecast rule
  C=$(grep -o "curves saved to [^ ]*" "$D/smoke2_o1e_$s/job.log" | tail -n 1 | cut -d' ' -f4)
  python3 -m orange_rl.forecast_check "$C" --boot 2000 >> "$LOG" 2>&1 || stop "smoke2_o1e_$s: forecast_check failed"
  grep -q "a_rule   ranking accuracy" "$LOG" || stop "smoke2_o1e_$s: no forecast log scored"
  say "smoke2_o1e_$s: forecast log scored (see this log)"
done
smoke smoke2_o1demo_b "$PKG/train_order_contact.py" --perception --low-level "$CB" --forecast rule --collect-demos 2 --smoke
python3 - "$R" >> "$LOG" 2>&1 <<'PY' || stop "smoke demos: C1 fields check failed"
import glob, sys, numpy as np
f = sorted(glob.glob(sys.argv[1] + '/demos_nearest_v9pt_shortest_fcrule_contact_smoke.npz'))[-1]
d = np.load(f)
print(f, {k: d[k].shape for k in ('obs', 'picked', 'contact_cost', 'dt')})
assert 'contact_cost' in d.files and d['picked'].dtype.kind == 'f'
assert np.allclose(d['picked'] + d['contact_cost'], np.round(d['picked'] + d['contact_cost'])), 'picked + cost not 0/1'
print('DEMOS C1 FIELDS: PASS')
PY
smoke smoke2_o1tr_b "$PKG/train_order_contact.py" --perception --low-level "$CB" --forecast rule --imitation --free-finetune --smoke
smoke smoke2_fcfdet_b "$PKG/run_fcf_eval.py" --perception --pose-rule shortest --low-level "$CB" --forecast rule --determinism 3
say "order-c1 merged; smokes done: read the forecast_check lines, the demo fields and the determinism smoke (fcf_determinism.json)"
