#!/bin/bash
# Daily US refresh while the Mac is awake: launchd runs this every hour (and at login); it
# does the work at most once per New York date. `lab collect` stores only bars dated before
# New York's current date, so a session becomes storable at New York midnight (13:00 KST in
# summer, 14:00 in winter): it works when the New York weekday is Tue-Sat (the previous
# weekday's session), and the done / fail / log files are keyed by the New York date.
#   lab collect --market us             (daily bars, meta)
#   lab alloc forward run --market us   (paper forward test ->
#                                        data/logs/alloc-forward-us-latest.txt; skipped until
#                                        `lab alloc forward register --market us` was run)
# A sleeping or switched-off Mac simply skips; the next run catches up on missed days.
# Failures notify (an IP change makes Toss answer 403) and retry at most 3 times a day.
# Lock, done and fail files are separate from daily_kr.sh's.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UV="${UV:-$HOME/.local/bin/uv}"
OSASCRIPT="${OSASCRIPT:-/usr/bin/osascript}"
LOGDIR="$ROOT/data/logs"

# A lock directory that remembers its owner: one left by a dead process (a crash, a reboot) is
# removed instead of blocking every later run for good.
take_lock() {
  local dir="$1"
  if ! mkdir "$dir" 2>/dev/null; then
    local pid; pid=$(cat "$dir/pid" 2>/dev/null)
    if [ -n "$pid" ]; then
      kill -0 "$pid" 2>/dev/null && return 1          # the owner is still running
    elif [ -z "$(find "$dir" -maxdepth 0 -mmin +120 2>/dev/null)" ]; then
      return 1                                        # no owner written: stale only after 2 h
    fi
    rm -rf "$dir" && mkdir "$dir" 2>/dev/null || return 1
  fi
  echo $$ >"$dir/pid"
  return 0
}
drop_lock() { rm -rf "$1"; }

mkdir -p "$LOGDIR"
TODAY=$(TZ=America/New_York date +%F)
DOW=$(TZ=America/New_York date +%u)             # 1 = Monday ... 7 = Sunday

notify() {
  "$OSASCRIPT" -e "display notification \"$1\" with title \"auto-trading\"" >/dev/null 2>&1 || true
}

[ "$DOW" -ge 2 ] && [ "$DOW" -le 6 ] || exit 0
[ -e "$LOGDIR/us-done-$TODAY" ] && exit 0
FAILS=$(cat "$LOGDIR/us-fail-$TODAY" 2>/dev/null || echo 0)
[ "$FAILS" -lt 3 ] || exit 0
take_lock "$LOGDIR/.lock-us" || exit 0  # a run is already going
trap 'drop_lock "$LOGDIR/.lock-us"' EXIT

LOG="$LOGDIR/us-$TODAY.log"
cd "$ROOT" || exit 1
echo "== $(date) collect" >>"$LOG"
DAY_OK=0
DONE_MSG="미국 일봉·자산배분 가상 운용 갱신 완료 (data/logs/alloc-forward-us-latest.txt)"
if "$UV" run lab collect --market us >>"$LOG" 2>&1; then
  if [ -e "$ROOT/research/forward-alloc-us.json" ]; then
    echo "== $(date) alloc forward" >>"$LOG"
    if "$UV" run lab alloc forward run --market us >"$LOGDIR/alloc-forward-us-latest.txt" 2>>"$LOG"; then
      DAY_OK=1
    fi
  else
    echo "== $(date) alloc forward skipped: not registered" >>"$LOG"
    DONE_MSG="미국 일봉 갱신 완료 (자산배분 전진 시험은 미등록)"
    DAY_OK=1
  fi
fi
if [ "$DAY_OK" = 1 ]; then
  touch "$LOGDIR/us-done-$TODAY"
  notify "$DONE_MSG"
else
  echo $((FAILS + 1)) >"$LOGDIR/us-fail-$TODAY"
  if grep -qE "status=403|access_denied" "$LOG"; then
    notify "토스 연결 거부(403): 집 IP가 바뀐 듯 — 토스 콘솔에 새 IP 등록 필요"
  else
    notify "미국 수집·가상 운용 실패 — $LOG 확인"
  fi
fi
