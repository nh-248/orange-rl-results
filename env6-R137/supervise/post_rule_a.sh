#!/bin/bash
# Runs the FROZEN Rule A wording table once chain_o2 has read Rule A (agri-ws-54 note 2026-12-14: the post-read step must
# not depend on a Claude session). User crontab, hourly at :47. No judgment: verifies the frozen manifest, runs once,
# writes analysis/c1_order_rule_a_wording_d.txt, and records whether its WIN_lam1.0 agrees with rule_a.py's own verdict
# line (a disagreement is a BUG to report, not a choice). agri-ws-17, 2026-12-14.
D="$HOME/agri_ws/experiment_results/env6-R137/supervise"; A="$HOME/agri_ws/experiment_results/env6-R137/analysis"
OUT="$A/c1_order_rule_a_wording_d.txt"; NOTES="$D/OVERNIGHT_NOTES.md"
exec 9> "$D/.post_rule_a.lock"; flock -n 9 || exit 0
grep -q "Rule A read" "$D/chain_o2.log" 2>/dev/null || exit 0
[ -s "$OUT" ] && exit 0
cd "$HOME/agri_ws" || exit 1
source /opt/ros/iron/setup.bash; source install/setup.bash
(cd "$A" && sha256sum -c --quiet "$D/frozen_v2.sha256") || { echo "- $(date '+%F %T') [post_rule_a] frozen manifest check FAILED: wording not run" >> "$NOTES"; exit 1; }
python3 "$A/c1_order_rule_a_wording.py" d > "$OUT" 2>&1 || { echo "- $(date '+%F %T') [post_rule_a] wording script failed (see $OUT)" >> "$NOTES"; exit 1; }
V=$(grep -E "VERDICT \[direct\]" "$A/c1_order_rule_a_reading_d.txt" | tail -n 1)
W=$(grep -E "learner - lam +pooled 120" "$OUT" | grep -oE "criteria 1/2/4 (True|False)" | awk '{print $3}')
if echo "$V" | grep -q "WIN ON SEED 0"; then RV=True; else RV=False; fi
if [ -z "$V" ]; then AG="rule_a gave NO VERDICT line (see its reading file): not comparable"
elif [ "$RV" = "$W" ]; then AG="agree"; else AG="DISAGREE (BUG: report, do not choose)"; fi
echo "- $(date '+%F %T') [post_rule_a] wording table written ($OUT); rule_a verdict line: '$V'; wording WIN_lam1.0 = $W -> $AG" >> "$NOTES"
