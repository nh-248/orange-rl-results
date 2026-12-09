#!/bin/bash
# N1 in 6-R88 after N0s (user, 2026-11-16: "yes" to starting N1 automatically if the smokes pass).
# Replaces chain_n1_r85.sh / chain_n1b_r85.sh: the net check (net_envnet) fails on a script bug that the
# other session fixes only after N1 (no source edits tonight); R86 runs tomorrow, before anything depends on it.
# Waits for the N0s chain (pid 643398), then launches train_ll4_s0 -> train_ll4d_s0 (as R63 / R65) only if:
#  G1 smoke_ll4_r88 and smoke_ll4d_r88 ended with supervise exit code 0;
#  G2 the N0s smoke rule passed ("N0s smokes PASS": no traceback; direct escapes < 10%, stows < 5%);
#  G3 no MoveIt contact with the apron (catch_net_apron_*) in the two smokes (R85 fallback: notch the apron);
#  G4 the fruit-to-fruit smoke exercised the new release (release_on_* counter).
D="$HOME/agri_ws/experiment_results/env6-R88/supervise"
LOG="$D/chain_n1_r88.log"; N0R="$D/chain_n0s.log"
SUP="$HOME/agri_ws/src/orange_rl/scripts/supervise.sh"
PKG="$HOME/agri_ws/src/orange_rl/orange_rl"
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
stop() { say "STOP: $*; N1 NOT started"; exit 1; }
launch() { local name=$1; shift; sleep 120
  if busy; then stop "another simulator/supervisor is running before $name"; fi
  if ! stale; then stop "source differs from install before $name"; fi
  say "START $name: $SUP $name python3 $*"; "$SUP" "$name" python3 "$@"; local rc=$?; say "END $name: supervise exit code $rc"; return $rc; }
say "chain started (pid $$); waiting for the N0s chain (pid 643398)"
while kill -0 643398 2>/dev/null; do sleep 60; done
say "N0s chain ended"
for r in smoke_ll4_r88 smoke_ll4d_r88; do grep -q "END $r: supervise exit code 0" "$N0R" || stop "G1: $r did not end with exit code 0"; done
grep -q "N0s smokes PASS" "$N0R" || stop "G2: the N0s smoke rule failed (see chain_n0s.log)"
n=$(cat "$D"/smoke_ll4_r88/moveit_*.log "$D"/smoke_ll4d_r88/moveit_*.log 2>/dev/null | grep "contact between" | grep -c "catch_net_apron")
[ "$n" -eq 0 ] || stop "G3: $n MoveIt contacts with the apron (R85 fallback: notch the apron, re-check)"
grep "env stats this session" "$D/smoke_ll4d_r88/job.log" | tail -1 | grep -q "release_on_" || stop "G4: the direct smoke shows no release_on_* counter"
say "all gates passed (G1-G4)"
launch train_ll4_s0 "$PKG/run_fulltree_diagnostic.py" --seeds 0
launch train_ll4d_s0 "$PKG/run_fulltree_diagnostic.py" --direct --seeds 0
say "chain done (N1)"
