#!/bin/bash
# WATCHDOG: the hourly chain check WITHOUT a Claude session (user 2026-12-11: "lets make it that you can conduct the
# hourly checks without me"). Run by the user's crontab: hourly at :17, and at boot (+4 min). agri-ws-17, 2026-12-11.
# It does only what needs no judgment; everything else is noted for agri-ws-17 / the user in OVERNIGHT_NOTES.md:
#   - the chain named in watch.conf (CHAIN=<script>.sh in this folder; empty = nothing watched);
#   - ALIVE = the pid of its last "chain started (pid N)" line runs and /proc/N/cmdline names the script;
#   - not alive and its last line is HOLD: / STOP: / "<name> done"  -> a normal end: noted once, never relaunched;
#   - not alive otherwise (killed: reboot, power loss, OOM) -> RELAUNCH, only if no copy runs, the installed package
#     equals the source and git is clean (as the session guard), at most 3 relaunches per 24 h (then noted and left);
#   - alive but the newest job.log is > 60 min old -> noted (supervise.sh itself restarts a job stalled > 30 min);
#   - free disk < 5 GB -> noted.
# --dry: print the decision, change nothing.
D="$(cd "$(dirname "$0")" && pwd)"; NOTES="$D/OVERNIGHT_NOTES.md"; WLOG="$D/watchdog.log"
REPO="$HOME/agri_ws/src/orange_rl"; PKG="$REPO/orange_rl"; INST="$HOME/agri_ws/install/orange_rl/lib/python3.10/site-packages/orange_rl"
DRY=0; [ "$1" = "--dry" ] && DRY=1
exec 9> "$D/.watchdog.lock"; flock -n 9 || exit 0
now() { date '+%F %T'; }
note() { echo "- $(now) [watchdog] $*" >> "$NOTES"; echo "$(now) NOTE $*" >> "$WLOG"; }
[ -f "$D/watch.conf" ] || exit 0
CHAIN=$(grep -oE '^CHAIN=[A-Za-z0-9_.-]+' "$D/watch.conf" | cut -d= -f2)
[ -n "$CHAIN" ] || exit 0
NAME="${CHAIN%.sh}"; CLOG="$D/$NAME.log"
[ -f "$CLOG" ] || { echo "$(now) $CHAIN: no log yet" >> "$WLOG"; exit 0; }
P=$(grep -o 'chain started (pid [0-9]*' "$CLOG" | tail -n 1 | grep -o '[0-9]*$')
alive() { [ -n "$1" ] && kill -0 "$1" 2>/dev/null && tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null | grep -q "$CHAIN"; }
other() { for p in /proc/[0-9]*; do tr '\0' ' ' < "$p/cmdline" 2>/dev/null | grep -qE "bash [^ ]*$CHAIN( |$)" && return 0; done; return 1; }
FREE=$(df --output=avail -BG "$HOME" | tail -n 1 | tr -dc '0-9')
[ "${FREE:-99}" -lt 5 ] && note "disk free ${FREE} GB < 5 GB"
if alive "$P"; then
  J=$(ls -t "$D"/*/job.log 2>/dev/null | head -n 1)
  if [ -n "$J" ] && [ $(( $(date +%s) - $(stat -c %Y "$J") )) -gt 3600 ]; then
    note "$CHAIN alive (pid $P) but $(basename "$(dirname "$J")")/job.log is $(( ($(date +%s) - $(stat -c %Y "$J")) / 60 )) min old"
  fi
  echo "$(now) $CHAIN alive (pid $P); disk ${FREE} GB" >> "$WLOG"; exit 0
fi
LAST=$(tail -n 1 "$CLOG")
if echo "$LAST" | grep -qE "HOLD: |STOP: | $NAME done"; then
  grep -qF "ended: $LAST" "$NOTES" 2>/dev/null || note "$CHAIN ended: $LAST"
  echo "$(now) $CHAIN ended normally; nothing to do" >> "$WLOG"; exit 0
fi
if other; then echo "$(now) $CHAIN: another copy runs (relaunched elsewhere)" >> "$WLOG"; exit 0; fi
N=$(grep -c "RELAUNCH by watchdog" "$CLOG"); RECENT=0
while read -r d t _; do [ $(( $(date +%s) - $(date -d "$d $t" +%s) )) -lt 86400 ] && RECENT=$((RECENT+1)); done \
  < <(grep "RELAUNCH by watchdog" "$CLOG")
[ "$RECENT" -ge 3 ] && { note "$CHAIN died again (pid $P); 3 relaunches in 24 h already: left for agri-ws-17 / the user"; exit 0; }
for f in "$PKG"/*.py; do cmp -s "$f" "$INST/$(basename "$f")" || { note "$CHAIN died; NOT relaunched: install differs ($(basename "$f"))"; exit 0; }; done
git -C "$REPO" diff --quiet HEAD -- orange_rl/ offline_checks/ || { note "$CHAIN died; NOT relaunched: uncommitted src changes"; exit 0; }
if [ $DRY = 1 ]; then echo "DRY: would relaunch $CHAIN (pid $P dead, last line: $LAST)"; exit 0; fi
echo "$(now) RELAUNCH by watchdog: $CHAIN (pid $P) was dead without a HOLD/STOP/done line (uptime: $(uptime -p))" >> "$CLOG"
cd "$D" && setsid nohup bash "$D/$CHAIN" > "$D/$NAME.nohup" 2>&1 < /dev/null &
note "$CHAIN relaunched (previous pid $P dead without HOLD/STOP/done; $(uptime -p)); runs resume from checkpoints / partial records"
exit 0
