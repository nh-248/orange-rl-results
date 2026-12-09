#!/bin/bash
# R124 (user decisions 2026-11-29: R120 "Reverse out, then map" + stop "where it becomes firm"; R122 safety net "Yes, add it";
# "Re-evaluate, don't retrain" -> --policies-from): apply ONE patch (both conditions).
# (Template: apply_r119.sh.) Apply the camera patch (user approval 2026-11-27 "yes to your first / second suggestion", the
# unified contact rule "Unify now", and the run permission until Sun 29 Nov; reviewed by agri-ws-e1)
# in PATCH APPLY ORDER, then ONE colcon build, the install check and the FULL offline suite. Any failure:
# all applied patches are reversed, rebuilt, STOP (nothing committed). Pass: one commit.
# Run only when no simulator is active (V7w finished) and after V7w is logged.
D="$HOME/agri_ws/experiment_results/env6-R88/supervise"
LOG="$D/apply_r124.log"
REPO="$HOME/agri_ws/src/orange_rl"; PKG="$REPO/orange_rl"
INST="$HOME/agri_ws/install/orange_rl/lib/python3.10/site-packages/orange_rl"
P=(r124_reverse_settle)
SHA=(5779af81c7eebcf4)
MSG=("Revision 6-R124: camera reverse-out after a firm contact (stop where it becomes firm, then map; R120) + the settle safety net in both conditions (R122) + --policies-from for evaluating 6-R88 policies (agri-ws-17, reviewed by agri-ws-e1; user 2026-11-29)")
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
stop() { say "STOP: $*"; exit 1; }
cd "$HOME/agri_ws" || exit 1
source /opt/ros/iron/setup.bash
source install/setup.bash
busy() { pgrep -f "^(/usr/bin/|/bin/)?bash [^ ]*scripts/supervise\.sh " > /dev/null || pgrep -x gzserver > /dev/null; }
stale() { local d=0
  for f in "$PKG"/*.py; do cmp -s "$f" "$INST/$(basename "$f")" || { say "stale install: $(basename "$f")"; d=1; }; done; return $d; }
busy && stop "a simulator/supervisor is running"
git -C "$REPO" diff --quiet HEAD -- orange_rl/ offline_checks/ || stop "orange_rl/ or offline_checks/ has uncommitted changes"
grep -q '^ENV_REVISION = "6-R119"' "$PKG/env_revision.py" || stop "ENV_REVISION is not 6-R119 before the patch"
for k in 0; do
  [ "$(sha256sum "$D/${P[$k]}.patch" | cut -c1-16)" = "${SHA[$k]}" ] || stop "${P[$k]}.patch checksum changed"
done
cd "$REPO" || exit 1
APPLIED=()
revert_patches() { for ((j=${#APPLIED[@]}-1; j>=0; j--)); do patch -p0 -R --no-backup-if-mismatch < "$D/${APPLIED[$j]}.patch" >> "$LOG" 2>&1; done; }
for k in 0; do
  patch -p0 --dry-run < "$D/${P[$k]}.patch" >> "$LOG" 2>&1 || { revert_patches; stop "dry run of ${P[$k]} failed (earlier ones reversed)"; }
  patch -p0 --no-backup-if-mismatch < "$D/${P[$k]}.patch" >> "$LOG" 2>&1 || { revert_patches; stop "applying ${P[$k]} failed (earlier ones reversed)"; }
  APPLIED+=("${P[$k]}"); say "applied ${P[$k]}"
done
revert() { cd "$REPO"; revert_patches; git -C "$REPO" status --short >> "$LOG"
  (cd "$HOME/agri_ws" && colcon build --packages-select orange_rl >> "$LOG" 2>&1); stop "$1 (all patches reversed, rebuilt)"; }
(cd "$HOME/agri_ws" && colcon build --packages-select orange_rl >> "$LOG" 2>&1) || revert "colcon build failed"
stale || revert "install differs from source after the build"
say "rebuilt; running the full offline suite"
FAIL=0
for c in "$REPO"/offline_checks/check_*.py; do
  out=$(cd "$REPO" && timeout 900 python3 "$c" 2>&1); rc=$?
  if [ $rc -ne 0 ]; then FAIL=$((FAIL+1)); say "CHECK FAIL $(basename "$c") rc=$rc"; echo "$out" | tail -n 15 >> "$LOG"; fi
done
(cd "$REPO" && timeout 900 bash offline_checks/check_supervise.sh >> "$LOG" 2>&1) || { FAIL=$((FAIL+1)); say "CHECK FAIL check_supervise.sh"; }
[ $FAIL -eq 0 ] || revert "$FAIL offline check(s) failed"
N=$(ls "$REPO"/offline_checks/check_*.py | wc -l)
say "full offline suite PASS ($N python checks + check_supervise.sh)"
FILES=$(grep "^+++ " "$D/${P[0]}.patch" | awk '{print $2}' | sort -u | tr '\n' ' ')
git -C "$REPO" add -- $FILES && git -C "$REPO" commit -q -m "${MSG[0]}

Patch env6-R88/supervise/${P[0]}.patch sha256 ${SHA[0]}...; full offline suite PASS ($N python checks + check_supervise.sh); rebuilt. Full-knowledge simulation changed on purpose (the safety net, wall time only).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $FILES || stop "git commit failed (patch applied + built, suite passed)"
say "committed $(git -C "$REPO" log --oneline -1)"
say "apply_r124 DONE: revision $(grep '^ENV_REVISION' "$PKG/env_revision.py")"
