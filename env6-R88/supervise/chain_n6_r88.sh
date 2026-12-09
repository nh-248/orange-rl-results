#!/bin/bash
# After the 6-R88 hold point (user, 2026-11-18: "agree on your suggestions, lets go ahead"):
#   fine-tuned fruit-to-fruit selector goes forward, its trainer settings committed (b598b18) and built;
#   1. V3  rules_v6dpt            = run_hier_eval_only.py --direct --perception --low-level <fine-tuned>
#   2. V1h rules_v6_poseshortest  = run_hier_eval_only.py --pose-rule shortest   (R93's pre-set rule, as R77)
#   3. S1 escalation rules_v6d_nocarrydown_llft6 = --direct --no-carry-down --low-level <fine-tuned>
#      --arms easiest,keystone,lam0.5,lam1.0,random,tsp   (R96's pre-set rule; paired with the V2 re-run)
# N9 (pose oracle) needs code first and is not in this chain. Any failure stops the chain.
D="$HOME/agri_ws/experiment_results/env6-R88/supervise"; R="$HOME/agri_ws/experiment_results/env6-R88"
LOG="$D/chain_n6_r88.log"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
REPO="$HOME/agri_ws/src/orange_rl"; PKG="$REPO/orange_rl"
INST="$HOME/agri_ws/install/orange_rl/lib/python3.10/site-packages/orange_rl"
FT_LL="$R/lowlevel_v4d_ft_lambda0.0_seed0_selected"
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
say "chain started (pid $$)"
# guard (agri-ws-e1): V3 must never run on the 6-R61 direct values; the settings must be committed AND installed
F="$INST/run_hier_experiments.py"
grep -q "^TIME_BUDGET_S_DIRECT = 73.0 " "$F" && grep -q "^RHO_FRUIT_PER_H_DIRECT = 203.2 " "$F" \
  && grep -q "^TIME_CAP_S_DIRECT = 232 " "$F" || stop "installed run_hier_experiments.py lacks the R98 direct settings"
git -C "$REPO" diff --quiet HEAD -- orange_rl/run_hier_experiments.py || stop "run_hier_experiments.py has uncommitted changes"
[ -f "$FT_LL.zip" ] && [ -f "${FT_LL}_meta.json" ] || stop "fine-tuned selector missing"
say "settings check PASS (installed + committed: $(git -C "$REPO" log --oneline -1 -- orange_rl/run_hier_experiments.py))"
launch rules_v6dpt "$PKG/run_hier_eval_only.py" --direct --perception --low-level "$FT_LL" || stop "V3 rules_v6dpt failed"
launch rules_v6_poseshortest "$PKG/run_hier_eval_only.py" --pose-rule shortest || stop "V1h rules_v6_poseshortest failed"
launch rules_v6d_nocarrydown_llft6 "$PKG/run_hier_eval_only.py" --direct --no-carry-down --low-level "$FT_LL" \
  --arms easiest,keystone,lam0.5,lam1.0,random,tsp || stop "S1 escalation failed"
say "chain done (V3, V1h, S1 escalation; N9 waits for its code)"
