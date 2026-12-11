#!/bin/bash
# POST-CHAIN QUEUE steps 8-9 (user 2026-12-09: "you have the permission for all this"; ROBUSTNESS_PLAN): the camera
# ORDER LEARNER under C1. [camera] 6-R137, objective C1, pose level SHORTEST (R149), the C1 END selector forecasting.
#   0. waits for merge_order_c1.sh to finish its smokes (any STOP there -> hold here)
#   1. o1_cal_b / o1_cal_d: run_order_contact_eval.py --forecast rule --trees 60 --arms nearest,lam1.0 (calibration =
#      Rule A's fresh comparators); cam_check health limits
#   2. FROZEN c1_q10_gate.py (sha256 18563ae5...) per cycle -> forecast mode; a STOP there -> HOLD (the user decides)
#   3. HAND-OFF: waits for $D/o1_q10_logged (agri-ws-17 writes it after the Q10 result is in the ledger)
#   4. per cycle: smoke demos (2) + smoke training with the Q10 mode; demonstrations (150 trees); training
#      (--imitation --free-finetune --seeds 0 --steps 5000; the V6 recipe, R55)
#   5. per cycle: o1_sel (selection trees 9200-9229, --arms nearest,learned --snapshots 1000..5000; R111) -> FROZEN
#      c1_order_rule_a.py select (Q1: highest marketable) -> o1_val (trees 9000-9059, the selected snapshot + best /
#      END models) -> FROZEN Rule A reading (sha256 5bc040dd...) -> env6-R137/analysis/c1_order_rule_a_reading.txt
#   6. F-CF (descriptive, fixed setting): run_fcf_eval.py per cycle, then --score; then STOP (ledger + the user).
R="$HOME/agri_ws/experiment_results/env6-R137"; D="$R/supervise"; A="$R/analysis"; AN6="$HOME/agri_ws/experiment_results/env6-R124/analysis"
LOG="$D/chain_o1.log"; PREV="$D/merge_order_c1.log"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
REPO="$HOME/agri_ws/src/orange_rl"; PKG="$REPO/orange_rl"
INST="$HOME/agri_ws/install/orange_rl/lib/python3.10/site-packages/orange_rl"
EVO="$PKG/run_order_contact_eval.py"; TRO="$PKG/train_order_contact.py"; FCF="$PKG/run_fcf_eval.py"
CB="$R/lowlevel_v4pt_contact_lambda0.0_seed0_final"; CD="$R/lowlevel_v4dpt_contact_lambda0.0_seed0_final"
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
curves() { grep -o "curves saved to [^ ]*" "$D/$1/job.log" 2>/dev/null | tail -n 1 | cut -d' ' -f4; }
check() { local c; c=$(curves "$1"); [ -n "$c" ] && [ -f "$c" ] || hold "$1: no curves file"
  case "$c" in *_contact/*) ;; *) hold "$1: curves not in a *_contact folder";; esac
  python3 "$AN6/cam_check.py" "$c" "$1" > "$A/auto_$1.txt" 2>&1 || hold "$1: $(tail -n 1 "$A/auto_$1.txt")"
  say "health limits PASS $1 (env6-R137/analysis/auto_$1.txt)"; }
sha_ok() { [ "$(sha256sum "$A/$1" | cut -c1-16)" = "$2" ] || stop "$1 is not the frozen version ($2)"; }
cyc_args() { if [ "$1" = b ]; then echo "--perception"; else echo "--perception --direct"; fi; }
cyc_ll() { if [ "$1" = b ]; then echo "$CB"; else echo "$CD"; fi; }
prefix() { echo "hier_v9if$([ "$1" = d ] && echo d)pt_cnt_fc$2_contact"; }
say "chain started (pid $$); waiting for merge_order_c1.sh"
N0=$(grep -cE "STOP: " "$PREV" 2>/dev/null)
until grep -q "order-c1 merged; smokes done" "$PREV" 2>/dev/null; do
  [ "$(grep -cE "STOP: " "$PREV")" -gt "$N0" ] && hold "merge_order_c1.sh stopped"
  sleep 120
done
git -C "$REPO" diff --quiet HEAD -- orange_rl/ offline_checks/ || stop "uncommitted changes in orange_rl/ or offline_checks/"
sha_ok c1_q10_gate.py 18563ae5589b0b9e; sha_ok c1_order_rule_a.py 5bc040dd70cc563e; sha_ok c1_order_rule_bc.py 983509c70c0735e2
# 1. calibration (fresh comparators + the forecast logs)
for s in b d; do
  launch o1_cal_$s "$EVO" $(cyc_args $s) --pose-rule shortest --low-level "$(cyc_ll $s)" --forecast rule --trees 60 \
    --arms nearest,lam1.0 || hold "o1_cal_$s failed"; check o1_cal_$s
done
# 2. the Q10 gate
for s in b d; do
  python3 "$A/c1_q10_gate.py" $s > "$A/c1_q10_gate_$s.txt" 2>&1 || hold "Q10 gate $s crashed (see analysis/c1_q10_gate_$s.txt)"
  M=$(python3 -c "import json; print(json.load(open('$A/c1_q10_gate_$s.json'))['forecast_mode'])")
  # agri-ws-54 (2026-12-11): the gate's 95% match check is skipped when no attempt carries rule_pose_match; under
  # --pose-rule shortest that list is never empty, so N = 0 is a STOP here
  grep -qE "rule-pose match [0-9.na]+% of 0$" "$A/c1_q10_gate_$s.txt" && hold "Q10 gate $s: rule-pose match on 0 attempts"
  [ "$M" = rule ] || [ "$M" = best ] || [ "$M" = off ] || hold "Q10 gate $s gives no forecast mode ($M): see analysis/c1_q10_gate_$s.txt"
  say "Q10 gate $s: forecast mode $M"
done
# 3. hand-off: the Q10 result is logged before the training starts (log-before-next-item rule)
until [ -f "$D/o1_q10_logged" ]; do sleep 300; done
say "hand-off: o1_q10_logged present"
# 4-5. per cycle
for s in b d; do
  M=$(python3 -c "import json; print(json.load(open('$A/c1_q10_gate_$s.json'))['forecast_mode'])")
  P=$(prefix $s "$M"); LL=$(cyc_ll $s)
  launch o1_smokedemo_$s "$TRO" $(cyc_args $s) --low-level "$LL" --forecast "$M" --collect-demos 2 --smoke || hold "o1_smokedemo_$s failed"
  launch o1_smoke_$s "$TRO" $(cyc_args $s) --low-level "$LL" --forecast "$M" --imitation --free-finetune --smoke || hold "o1_smoke_$s failed"
  launch o1_demos_$s "$TRO" $(cyc_args $s) --low-level "$LL" --forecast "$M" --collect-demos 150 || hold "o1_demos_$s failed"
  launch o1_train_$s "$TRO" $(cyc_args $s) --low-level "$LL" --forecast "$M" --imitation --free-finetune --seeds 0 \
    --steps 5000 || hold "o1_train_$s failed"
  [ -f "$R/${P}_seed0.zip" ] && [ -f "$R/${P}_c1_meta.json" ] || hold "o1_train_$s: model or sidecar missing (${P})"
  launch o1_sel_$s "$EVO" $(cyc_args $s) --pose-rule shortest --low-level "$LL" --forecast "$M" --selection-trees --trees 30 \
    --arms nearest,learned --models "$P" --seeds 0 --snapshots --snapshot-steps 1000,2000,3000,4000,5000 || hold "o1_sel_$s failed"
  python3 "$A/c1_order_rule_a.py" select $s > "$A/c1_order_selection_$s.txt" 2>&1 || hold "selection $s failed (see analysis)"
  ST=$(python3 -c "import json; print(json.load(open('$A/c1_order_selection_$s.json'))['selected_step'])")
  say "selection $s: s0@$ST"
  launch o1_val_$s "$EVO" $(cyc_args $s) --pose-rule shortest --low-level "$LL" --forecast "$M" --trees 60 --arms learned \
    --models "$P" --seeds 0 --snapshots --snapshot-steps "$ST" || hold "o1_val_$s failed"; check o1_val_$s
done
python3 "$A/c1_order_rule_a.py" > "$A/c1_order_rule_a_reading.txt" 2>&1 || hold "Rule A reading crashed (see analysis)"
say "Rule A read: env6-R137/analysis/c1_order_rule_a_reading.txt"
# 6. F-CF (descriptive)
for s in b d; do
  launch o1_fcf_$s "$FCF" $(cyc_args $s) --pose-rule shortest --low-level "$(cyc_ll $s)" --forecast rule --trees 60 || hold "o1_fcf_$s failed"
  F=$(grep -o "F-CF saved to [^ ]*" "$D/o1_fcf_$s/job.log" | tail -n 1 | cut -d' ' -f4)
  python3 "$FCF" --score "$F" > "$A/c1_fcf_score_$s.txt" 2>&1 || hold "F-CF score $s failed"
done
say "chain_o1 done: calibration, Q10, training, selection, validation, Rule A and F-CF -> STOP; the ledger and the user next"
