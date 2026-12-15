#!/bin/bash
# Merge branch order-v2 (R150: the C1 selector executes; live forecast on K replays; log v2; trainer --pose-level /
# --forecast-k / constants file; F-CF with the selector, --at-decision, prefix retries; --extra-trees; agri-ws-17,
# reviewed by agri-ws-54) into src. Commit-first, build + full suite, reset --keep rollback, STOP. Then the smokes,
# fruit to fruit first (user 2026-12-11), each a hard gate:
#   smoke3_o1e_d     run_order_contact_eval.py --smoke --arms nearest, the selector executing, --forecast live --forecast-k 3;
#                    forecast_check + the forecast's wall time per decision (the cost report, agri-ws-54 fix 3)
#   smoke3_demo_d    train_order_contact.py --collect-demos 2 --smoke (selector, live, K 3)
#   smoke3_tr_d      train_order_contact.py --imitation --free-finetune --smoke (selector, live, K 3)
#   smoke3_fcfdet_d  run_fcf_eval.py --determinism 3 (selector; the tolerant state comparison)
# ENV_REVISION stays 6-R137 (new-file / own-class changes only). (Derived from merge_order_c1.sh.)
R="$HOME/agri_ws/experiment_results/env6-R137"; D="$R/supervise"; LOG="$D/merge_order_v2.log"
REPO="$HOME/agri_ws/src/orange_rl"; PKG="$REPO/orange_rl"
INST="$HOME/agri_ws/install/orange_rl/lib/python3.10/site-packages/orange_rl"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
BR="order-v2"; HEAD_W=$(git -C "$REPO" rev-parse "$BR")
ALLOWED="offline_checks/check_order_c1.py orange_rl/forecast_check.py orange_rl/order_c1_env.py orange_rl/run_fcf_eval.py orange_rl/run_order_contact_eval.py orange_rl/train_order_contact.py "
CD="$R/lowlevel_v4dpt_contact_lambda0.0_seed0_final"
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
stop() { say "STOP: $*"; exit 1; }
cd "$HOME/agri_ws" || exit 1
source /opt/ros/iron/setup.bash; source install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$HOME/cyclonedds_lo.xml"
pgrep -x gzserver > /dev/null && stop "a simulator is running"
git -C "$REPO" diff --quiet HEAD -- orange_rl/ offline_checks/ config/ urdf/ package.xml setup.py || stop "uncommitted changes"
PRE=$(git -C "$REPO" rev-parse HEAD)
if ! git -C "$REPO" merge-base --is-ancestor "$HEAD_W" HEAD; then
  [ "$(git -C "$REPO" diff --name-only "$(git -C "$REPO" merge-base HEAD "$HEAD_W")" "$HEAD_W" | sort | tr '\n' ' ')" = "$ALLOWED" ] \
    || stop "the branch touches files outside the reviewed list"
  git -C "$REPO" merge --no-ff --no-commit "$HEAD_W" >> "$LOG" 2>&1 || { git -C "$REPO" merge --abort; stop "merge failed"; }
  git -C "$REPO" commit -q -m "Merge branch order-v2 ($(git -C "$REPO" rev-parse --short "$HEAD_W")): R150, the C1 selector executes the poses; live forecast on K replays (log v2); --extra-trees (agri-ws-17, reviewed by agri-ws-54; user 2026-12-11)

Forecast 'live' = the selector's max Q on K independent live execution replays (all K logged), pred_pose + a second
replay of the chosen fruit for the distributional sanity check, the forecast's wall time; trainer --pose-level selector /
shortest (the ablation) and --forecast-k, rho / cap from the frozen constants file, mismatched forecast refused; F-CF
with the selector, --at-decision D with prefix rejection sampling, repeats every 2nd tree, tolerant state comparison;
run_order_contact_eval.py --extra-trees (9400-9459). Committed before the suite.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" || { git -C "$REPO" merge --abort; stop "commit failed"; }
  say "merge committed (suite next): $(git -C "$REPO" log --oneline -1)"
  undo() { git -C "$REPO" reset --keep "$PRE" >> "$LOG" 2>&1; (cd "$HOME/agri_ws" && colcon build --packages-select orange_rl >> "$LOG" 2>&1)
           stop "$1 (merge commit rolled back with reset --keep to $PRE, rebuilt)"; }
  (cd "$HOME/agri_ws" && colcon build --packages-select orange_rl >> "$LOG" 2>&1) || undo "colcon build failed"
  for f in "$PKG"/*.py; do cmp -s "$f" "$INST/$(basename "$f")" || undo "install differs: $(basename "$f")"; done
  BASE="$D/.head_wt_v2"; rm -rf "$BASE"; git -C "$REPO" worktree prune; git -C "$REPO" worktree add -q --detach "$BASE" "$PRE"
  FAIL=0
  for c in "$REPO"/offline_checks/check_*.py; do
    (cd "$REPO" && timeout 1500 python3 "$c" > /dev/null 2>&1) && continue
    out=$(cd "$REPO" && timeout 1500 python3 "$c" 2>&1) && { say "retry PASS $(basename "$c")"; continue; }
    b="$BASE/offline_checks/$(basename "$c")"
    if [ -f "$b" ] && ! grep -q "/home/eue/agri_ws/src" "$c" && \
       ! (cd "$BASE" && PYTHONPATH="$BASE:$PYTHONPATH" timeout 1500 python3 "$b" > /dev/null 2>&1); then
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
smoke smoke3_o1e_d "$PKG/run_order_contact_eval.py" --perception --direct --smoke --arms nearest --low-level "$CD" --forecast live --forecast-k 3
C=$(grep -o "curves saved to [^ ]*" "$D/smoke3_o1e_d/job.log" | tail -n 1 | cut -d' ' -f4)
python3 -m orange_rl.forecast_check "$C" --boot 2000 >> "$LOG" 2>&1 || stop "smoke3_o1e_d: forecast_check failed"
python3 - "$C" >> "$LOG" 2>&1 <<'PY' || stop "smoke3_o1e_d: cost report failed"
import json, sys
D = json.load(open(sys.argv[1])); cv = D['curves']['nearest']
s = sum(e['percept'].get('forecast_compute_s', 0.0) for e in cv); n = sum(e['percept'].get('forecast_computes', 0) for e in cv)
dec = sum(len(e['percept'].get('forecast_log') or []) for e in cv)
per = s / max(dec, 1)
print(f'COST: forecast wall time {s:.1f} s over {n} computes and {dec} decisions = {per:.2f} s per decision (K 3)')
print(f'  projection: o1_cal 120 trees x 2 arms x ~5 decisions ~ {per * 1200 / 3600:.1f} h; training 5,000 decisions ~ '
      f'{per * 5000 / 3600:.1f} h; demos 150 trees x ~5 ~ {per * 750 / 3600:.1f} h (wall time added)')
PY
say "smoke3_o1e_d: forecast log scored + cost report (see this log)"
smoke smoke3_demo_d "$PKG/train_order_contact.py" --perception --direct --low-level "$CD" --forecast live --forecast-k 3 --collect-demos 2 --smoke
smoke smoke3_tr_d "$PKG/train_order_contact.py" --perception --direct --low-level "$CD" --forecast live --forecast-k 3 --imitation --free-finetune --smoke
smoke smoke3_fcfdet_d "$PKG/run_fcf_eval.py" --perception --direct --low-level "$CD" --forecast live --forecast-k 3 --determinism 3
F=$(grep -o "F-CF saved to [^ ]*" "$D/smoke3_fcfdet_d/job.log" | tail -n 1 | cut -d' ' -f4)
python3 -c "
import json; d=json.load(open('$F'))
for t in d['trees']: print('DETERMINISM', t['seed'], 'same after reset / decisions 1-3:', t['same_after_decision'], 'max joint diff', [round(x,4) for x in t['max_joint_diff']], 'max fruit diff', [round(x,4) for x in t['max_pos_diff']])
" >> "$LOG" 2>&1
say "order-v2 merged; smokes done: read the forecast_check lines, the cost report and the determinism lines"
