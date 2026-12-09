#!/bin/bash
# Apply n5_trainer_own_meta.patch (user 2026-12-04 "Yes, apply and relaunch"; reviewed by agri-ws-e1), then relaunch
# chain_n5_r137.sh. No environment change (ENV_REVISION stays 6-R137). Any failure -> patch reversed + rebuilt, STOP.
# Suite: default threads (simulator idle). A failed check is retried once; it may be excused as PRE-EXISTING only if it
# also fails on a clean HEAD worktree AND its source does not hard-code the src path (else that test would read the
# patched files again: the R137 lesson).
R="$HOME/agri_ws/experiment_results/env6-R137"; D="$R/supervise"; LOG="$D/apply_n5_fix.log"
REPO="$HOME/agri_ws/src/orange_rl"; PKG="$REPO/orange_rl"
INST="$HOME/agri_ws/install/orange_rl/lib/python3.10/site-packages/orange_rl"
P="$D/n5_trainer_own_meta.patch"; P_SHA="${P_SHA:-c9d26e081db7b094}"
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
stop() { say "STOP: $*"; exit 1; }
cd "$HOME/agri_ws" || exit 1
source /opt/ros/iron/setup.bash; source install/setup.bash
pgrep -x gzserver > /dev/null && stop "a simulator is running"
pgrep -f "^(/usr/bin/|/bin/)?bash [^ ]*chain_n5_r137\.sh" > /dev/null && stop "chain_n5_r137 is still running"
git -C "$REPO" diff --quiet HEAD -- orange_rl/ offline_checks/ || stop "uncommitted changes"
[ "$(sha256sum "$P" | cut -c1-16)" = "$P_SHA" ] || stop "patch checksum changed"
(cd "$REPO" && git apply --check "$P" && git apply "$P") >> "$LOG" 2>&1 || stop "apply failed"
rev() { (cd "$REPO" && git apply -R "$P"; rm -f offline_checks/check_camera_trainer_meta.py) >> "$LOG" 2>&1
        (cd "$HOME/agri_ws" && colcon build --packages-select orange_rl >> "$LOG" 2>&1); stop "$1 (patch reversed, rebuilt)"; }
(cd "$HOME/agri_ws" && colcon build --packages-select orange_rl >> "$LOG" 2>&1) || rev "colcon build failed"
for f in "$PKG"/*.py; do cmp -s "$f" "$INST/$(basename "$f")" || rev "install differs: $(basename "$f")"; done
BASE="$D/.head_wt_n5"; rm -rf "$BASE"; git -C "$REPO" worktree prune; git -C "$REPO" worktree add -q --detach "$BASE" HEAD
FAIL=0
for c in "$REPO"/offline_checks/check_*.py; do
  (cd "$REPO" && timeout 900 python3 "$c" > /dev/null 2>&1) && continue
  out=$(cd "$REPO" && timeout 900 python3 "$c" 2>&1) && { say "retry PASS $(basename "$c")"; continue; }
  b="$BASE/offline_checks/$(basename "$c")"
  if [ -f "$b" ] && ! grep -q "/home/eue/agri_ws/src" "$c" && \
     ! (cd "$BASE" && PYTHONPATH="$BASE:$PYTHONPATH" timeout 900 python3 "$b" > /dev/null 2>&1); then
    say "PRE-EXISTING FAIL $(basename "$c") (fails on clean HEAD too; no hard-coded src path)"; echo "$out" | tail -n 5 >> "$LOG"; continue; fi
  FAIL=$((FAIL+1)); say "CHECK FAIL $(basename "$c")"; echo "$out" | tail -n 15 >> "$LOG"
done
git -C "$REPO" worktree remove --force "$BASE" >> "$LOG" 2>&1
(cd "$REPO" && timeout 900 bash offline_checks/check_supervise.sh >> "$LOG" 2>&1) || { FAIL=$((FAIL+1)); say "CHECK FAIL check_supervise.sh"; }
[ $FAIL -eq 0 ] || rev "$FAIL offline check(s) failed"
git -C "$REPO" add -- orange_rl/train_pose_selector_camera.py offline_checks/check_camera_trainer_meta.py && \
git -C "$REPO" commit -q -m "N5: the camera pose-selector trainer configures the env from its own settings (current revision), not the default 6-R88 selector's meta (refused in 6-R137) (agri-ws-17, reviewed by agri-ws-e1; user 2026-12-04)

Patch env6-R137/supervise/n5_trainer_own_meta.patch (sha256 $P_SHA...). No environment change (ENV_REVISION stays 6-R137).
New check_camera_trainer_meta.py (FAIL on the previous HEAD, PASS patched). Offline suite as logged in env6-R137/supervise/apply_n5_fix.log.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- orange_rl/train_pose_selector_camera.py offline_checks/check_camera_trainer_meta.py || stop "commit failed"
say "applied: $(git -C "$REPO" log --oneline -1)"
setsid nohup bash "$D/chain_n5_r137.sh" > "$D/chain_n5_r137.nohup" 2>&1 < /dev/null &
say "chain_n5_r137 relaunched (pid $!)"
