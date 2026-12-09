#!/bin/bash
# N4 (basket half) in 6-R88 after N2p + S1 (user, 2026-11-17: "yes to this suggestion" = queue N4 after S1,
# with the 6-R88 trainer settings applied first). V3 (fruit to fruit under the camera) is HELD: the direct
# rho check fails (25.6% > 25%, R95), so the pre-set rule's selector fine-tune is for the user to decide first.
# Waits for chain_n3_r88.sh (pid 795193). Then, only if that chain ended with "chain done" and nothing else
# holds the simulator:
#   1. applies n4_basket_settings.patch (basket budget / rho / cap / leave rule from V1, R92), checks the
#      values, commits the file (clean provenance hash), rebuilds orange_rl, checks src == install;
#   2. V4: rules_v6pt = run_hier_eval_only.py --perception (as the plan's V4 command).
D="$HOME/agri_ws/experiment_results/env6-R88/supervise"
LOG="$D/chain_n4_r88.log"; N3LOG="$D/chain_n3_r88.log"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
REPO="$HOME/agri_ws/src/orange_rl"; PKG="$REPO/orange_rl"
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
say "chain started (pid $$); waiting for chain_n3_r88 (pid 795193)"
while kill -0 795193 2>/dev/null; do sleep 60; done
say "chain_n3_r88 ended"
grep -q "chain done" "$N3LOG" || stop "chain_n3_r88 did not finish (see its log); nothing patched or launched"
sleep 120
if busy; then stop "a simulator/supervisor is still running; nothing patched"; fi
cd "$REPO" || stop "no repo"
patch -p0 --dry-run < "$D/n4_basket_settings.patch" >> "$LOG" 2>&1 || stop "the settings patch does not apply cleanly"
patch -p0 < "$D/n4_basket_settings.patch" >> "$LOG" 2>&1 || stop "patch failed"
F="$PKG/run_hier_experiments.py"
if ! python3 -c "import ast; ast.parse(open('$F').read())" \
   || ! grep -q "^TIME_BUDGET_S = 106.0 " "$F" || ! grep -q "^RHO_FRUIT_PER_H = 170.2 " "$F" \
   || ! grep -q "^TIME_CAP_S = 399 " "$F"; then
  patch -p0 -R < "$D/n4_basket_settings.patch" >> "$LOG" 2>&1; stop "settings check FAILED; patch reverted"
fi
say "settings patch applied and checked (basket: budget 106 s, rho 170.2, cap 399 s, leave never)"
git -C "$REPO" commit -q -m "6-R88 basket trainer settings from V1 (R92): TIME_BUDGET_S 106, RHO 170.2, TIME_CAP_S 399, DEMO_LEAVE never

Direct settings not updated: the direct rho check fails (25.6% > 25%, R95); the selector
fine-tune is for the user to decide. Applied by chain_n4_r88.sh after the N2p / S1 chain.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- orange_rl/run_hier_experiments.py >> "$LOG" 2>&1 \
  || stop "git commit of the settings failed (patch applied, not built)"
say "settings committed: $(git -C "$REPO" log --oneline -1)"
cd "$HOME/agri_ws" || exit 1
colcon build --packages-select orange_rl >> "$LOG" 2>&1 || stop "colcon build failed"
stale || stop "install still differs from src after the build"
say "rebuilt; src == install"
launch rules_v6pt "$PKG/run_hier_eval_only.py" --perception || stop "rules_v6pt failed"
say "chain done (V4; V3 held for the user's decision on the direct rho check)"
