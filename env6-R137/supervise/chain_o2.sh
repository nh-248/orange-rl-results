#!/bin/bash
# The camera ORDER LEARNER, FRUIT TO FRUIT (user 2026-12-11: fruit to fruit first, basket at the very end), the C1
# selector executing the poses (ledger R150), live forecast on K = 3 replays (c1_ik_K_d.json). Replaces chain_o1.sh
# (held 2026-12-11 for the joint review). Go: user 2026-12-09 ("you have the permission for all this") + the review
# decisions of 2026-12-11 (consecutive-pair Q10, 120-tree Rule A, sequential seeds, F-CF before training).
#   0. waits for merge_order_v2.sh's smokes (any STOP there -> hold)
#   1. F-CF (descriptive, gates nothing): o1_fcf_d1_d at decision 1 (60 trees, repeats every 2nd tree), then
#      o1_fcf_d4_d at decision 4 ONLY if the determinism smoke had the same state after reset and decisions 1-3 on
#      every tree (pre-set); each scored with run_fcf_eval.py --score
#   2. o1_cal_d (9000-9059) + o1_cal_d_x (9400-9459): --arms nearest,lam1.0, --forecast live --forecast-k K; health
#   3. FROZEN c1_order_constants.py d (rho, cap) and c1_q10_gate.py d -> forecast mode; no mode -> HOLD
#   4. HAND-OFF: waits for $D/o1_q10_logged_d (agri-ws-17 writes the ledger entry, then the marker)
#   5. smoke demos + smoke training (the Q10 mode, K), demos (150 trees), training (--imitation --free-finetune --seeds 0
#      --steps 5000), o1_sel_d (selection trees, snapshots 1000-5000) -> FROZEN Rule A select -> o1_val_d + o1_val_d_x
#      (the selected snapshot + best / END) -> FROZEN Rule A read -> STOP (the ledger + the user; seed 1 only after a
#      seed-0 headline win; the shortest ablation and the basket on the user's go)
R="$HOME/agri_ws/experiment_results/env6-R137"; D="$R/supervise"; A="$R/analysis"; AN6="$HOME/agri_ws/experiment_results/env6-R124/analysis"
LOG="$D/chain_o2.log"; PREV="$D/merge_order_v2.log"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
REPO="$HOME/agri_ws/src/orange_rl"; PKG="$REPO/orange_rl"
INST="$HOME/agri_ws/install/orange_rl/lib/python3.10/site-packages/orange_rl"
EVO="$PKG/run_order_contact_eval.py"; TRO="$PKG/train_order_contact.py"; FCF="$PKG/run_fcf_eval.py"
LL="$R/lowlevel_v4dpt_contact_lambda0.0_seed0_final"; CY=(--perception --direct)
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
FROZEN="c1_order_constants.py c1_q10_gate.py c1_order_rule_a.py c1_order_rule_bc.py"
sha_ok() { [ -f "$D/frozen_v2.sha256" ] || stop "frozen_v2.sha256 missing"; (cd "$A" && sha256sum -c --quiet "$D/frozen_v2.sha256") || stop "a reading script differs from its frozen version"; }
K=$(python3 -c "import json; print(json.load(open('$A/c1_ik_K_d.json'))['K'])")
say "chain started (pid $$); K = $K; waiting for merge_order_v2.sh"
N0=$(grep -cE "STOP: " "$PREV" 2>/dev/null)
until grep -q "order-v2 merged; smokes done" "$PREV" 2>/dev/null; do
  [ "$(grep -cE "STOP: " "$PREV")" -gt "$N0" ] && hold "merge_order_v2.sh stopped"
  sleep 120
done
git -C "$REPO" diff --quiet HEAD -- orange_rl/ offline_checks/ || stop "uncommitted changes in orange_rl/ or offline_checks/"
sha_ok
# 1. F-CF (descriptive)
launch o1_fcf_d1_d "$FCF" "${CY[@]}" --low-level "$LL" --forecast live --forecast-k "$K" --trees 60 --at-decision 1 \
  --repeat-every 2 || hold "o1_fcf_d1_d failed"
F=$(grep -o "F-CF saved to [^ ]*" "$D/o1_fcf_d1_d/job.log" | tail -n 1 | cut -d' ' -f4)
python3 "$FCF" --score "$F" > "$A/c1_fcf_score_d1_d.txt" 2>&1 || hold "F-CF d1 score failed"
DET=$(grep -o "F-CF saved to [^ ]*" "$D/smoke3_fcfdet_d/job.log" | tail -n 1 | cut -d' ' -f4)
if python3 -c "import json,sys; d=json.load(open('$DET')); sys.exit(0 if all(all(t['same_after_decision']) and len(t['same_after_decision'])==4 for t in d['trees']) else 1)"; then
  launch o1_fcf_d4_d "$FCF" "${CY[@]}" --low-level "$LL" --forecast live --forecast-k "$K" --trees 60 --at-decision 4 \
    --repeat-every 2 || hold "o1_fcf_d4_d failed"
  F4=$(grep -o "F-CF saved to [^ ]*" "$D/o1_fcf_d4_d/job.log" | tail -n 1 | cut -d' ' -f4)
  python3 "$FCF" --score "$F4" > "$A/c1_fcf_score_d4_d.txt" 2>&1 || hold "F-CF d4 score failed"
else
  say "F-CF decision 4 NOT run: the determinism smoke did not reproduce the state through decision 3 on every tree (pre-set)"
fi
# 2. calibration, 120 trees
launch o1_cal_d "$EVO" "${CY[@]}" --low-level "$LL" --forecast live --forecast-k "$K" --trees 60 --arms nearest,lam1.0 \
  || hold "o1_cal_d failed"; check o1_cal_d
launch o1_cal_d_x "$EVO" "${CY[@]}" --low-level "$LL" --forecast live --forecast-k "$K" --trees 60 --arms nearest,lam1.0 \
  --extra-trees || hold "o1_cal_d_x failed"; check o1_cal_d_x
# 3. constants + Q10
sha_ok
python3 "$A/c1_order_constants.py" d > "$A/c1_order_constants_d.txt" 2>&1 || hold "constants failed (see analysis)"
python3 "$A/c1_q10_gate.py" d > "$A/c1_q10_gate_d.txt" 2>&1 || hold "Q10 gate crashed (see analysis/c1_q10_gate_d.txt)"
M=$(python3 -c "import json; print(json.load(open('$A/c1_q10_gate_d.json'))['forecast_mode'])")
[ "$M" = live ] || [ "$M" = best ] || hold "Q10 gate d gives no forecast mode ($M): see analysis/c1_q10_gate_d.txt"
say "Q10 gate d: forecast mode $M (K $K); constants: $(tail -n 1 "$A/c1_order_constants_d.txt")"
# 4. hand-off: ONE-TIME EXCEPTION (user 2026-12-12, "Launch, continue overnight"): training continues after the frozen
#    Q10 gate without waiting for the ledger entry; agri-ws-17 logs R151 (calibration + Q10) the next morning.
touch "$D/o1_q10_logged_d"
say "hand-off: continuing without waiting (user exception 2026-12-12); R151 to be logged the next morning"
# 5. training and the reading
P="hier_v9ifdpt_cnt_fc${M}_k${K}_plsel_contact"
launch o1_smokedemo_d "$TRO" "${CY[@]}" --low-level "$LL" --forecast "$M" --forecast-k "$K" --collect-demos 2 --smoke || hold "o1_smokedemo_d failed"
launch o1_smoke_d "$TRO" "${CY[@]}" --low-level "$LL" --forecast "$M" --forecast-k "$K" --imitation --free-finetune --smoke || hold "o1_smoke_d failed"
launch o1_demos_d "$TRO" "${CY[@]}" --low-level "$LL" --forecast "$M" --forecast-k "$K" --collect-demos 150 || hold "o1_demos_d failed"
launch o1_train_d "$TRO" "${CY[@]}" --low-level "$LL" --forecast "$M" --forecast-k "$K" --imitation --free-finetune --seeds 0 \
  --steps 5000 || hold "o1_train_d failed"
[ -f "$R/${P}_seed0.zip" ] && [ -f "$R/${P}_c1_meta.json" ] || hold "o1_train_d: model or sidecar missing ($P)"
launch o1_sel_d "$EVO" "${CY[@]}" --low-level "$LL" --forecast "$M" --forecast-k "$K" --selection-trees --trees 30 \
  --arms nearest,learned --models "$P" --seeds 0 --snapshots --snapshot-steps 1000,2000,3000,4000,5000 || hold "o1_sel_d failed"
sha_ok
python3 "$A/c1_order_rule_a.py" select d > "$A/c1_order_selection_d.txt" 2>&1 || hold "selection failed (see analysis)"
ST=$(python3 -c "import json; print(json.load(open('$A/c1_order_selection_d.json'))['selected_step'])")
say "selection d: s0@$ST"
launch o1_val_d "$EVO" "${CY[@]}" --low-level "$LL" --forecast "$M" --forecast-k "$K" --trees 60 --arms learned \
  --models "$P" --seeds 0 --snapshots --snapshot-steps "$ST" || hold "o1_val_d failed"; check o1_val_d
launch o1_val_d_x "$EVO" "${CY[@]}" --low-level "$LL" --forecast "$M" --forecast-k "$K" --trees 60 --arms learned \
  --models "$P" --seeds 0 --snapshots --snapshot-steps "$ST" --extra-trees || hold "o1_val_d_x failed"; check o1_val_d_x
sha_ok
python3 "$A/c1_order_rule_a.py" read d > "$A/c1_order_rule_a_reading_d.txt" 2>&1 || hold "Rule A reading crashed (see analysis)"
say "Rule A read: env6-R137/analysis/c1_order_rule_a_reading_d.txt"
say "chain_o2 done: fruit to fruit calibration, F-CF, Q10, training, selection, validation, Rule A -> STOP; the ledger and the user next"
