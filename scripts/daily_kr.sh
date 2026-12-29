#!/bin/bash
# Daily KR refresh while the Mac is awake: launchd runs this every hour (and at login); it
# does the work at most once per day (Tue-Sat KST: the previous weekday's bars), then
#   lab collect --market kr          (daily bars, KRX overlay, delisted, meta)
#   lab collect-events --market kr   (DART filings; failure is logged + notified but never
#                                     blocks forward nor marks the day failed; a failure is
#                                     asked again before each score try below)
#   lab forward --market kr          (forward-test report -> data/logs/forward-kr-latest.txt)
# After a successful day the AI paper account's inputs follow:
#   lab bot refresh              (flows of the ranked stocks, newer annual statements)
#   lab bot score                (the day's ranking; its own marker and 3 tries a day, so a
#                                 failure never marks the day above failed)
#   lab bot surge                (after a score: AI-4's volume-surge ranking, no Claude; own marker and 3
#                                 tries a day, own log surge-DATE.log, never notifies or blocks)
#   lab bot pick                 (after a score: Claude's choice for AI-2. Exit 3 = AI-2 is
#                                 off, asked again next hour; own marker and 3 tries a day.
#                                 Also alone on Sunday and Monday)
#   lab filings-read             (record only: Claude's reading of each new filing goes
#                                 to data/kr/filing-reads; own marker and 3 tries a day; a
#                                 failure never touches anything above. Exit 2 = some failed
#                                 or left over)
#   lab v5-record                (record only, after the plan: V5 top 10 beside the score's; own marker, 3
#                                 tries a day, own log v5-DATE.log, never notifies or blocks)
#   lab v6-record                (record only, after V5: V6 top 10 (market state + sector inputs)
#                                 beside the score's; own marker v6-done, 3 tries a day, own log
#                                 v6-DATE.log, never notifies or blocks)
#   lab bot plan                 (last, after a score: AI-3's buys and sells, asked of Claude
#                                 once a day and checked by code; uses the reads above when
#                                 there are any. Exit 3 = AI-3 is off, asked again next hour;
#                                 own marker, 1 try + at most 3 retries a day. Also alone on
#                                 Sunday and Monday)
# A sleeping or switched-off Mac simply skips; the next run catches up on missed days.
# Failures notify (an IP change makes Toss answer 403) and retry at most 3 times a day.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UV="${UV:-$HOME/.local/bin/uv}"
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
TODAY=$(TZ=Asia/Seoul date +%F)
DOW=$(TZ=Asia/Seoul date +%u)                  # 1 = Monday ... 7 = Sunday

notify() {
  /usr/bin/osascript -e "display notification \"$1\" with title \"auto-trading\"" >/dev/null 2>&1 || true
}

pick() {                                        # needs PICK_FAILS and LOG
  echo "== $(date) bot pick" >>"$LOG"
  "$UV" run lab bot pick >>"$LOG" 2>&1
  case $? in
    0) touch "$LOGDIR/pick-done-$TODAY" ;;
    3) ;;                                       # AI-2 is off
    *) echo $((PICK_FAILS + 1)) >"$LOGDIR/pick-fail-$TODAY"
       notify "AI-2 Claude 선택 실패 — $LOG 확인" ;;
  esac
}

# Rates sync, once a day, before anything can exit early: Toss hands out the US commission
# rate with a short end date, so it is refreshed daily (`lab sync` -> config/synced.yaml).
# Best effort: own marker, 3 tries a day, own log; it never holds the lock and a failure
# touches nothing else (a stale rate only shows the warning at the app's start).
SYNC_FAILS=$(cat "$LOGDIR/sync-fail-$TODAY" 2>/dev/null || echo 0)
if [ ! -e "$LOGDIR/sync-done-$TODAY" ] && [ "$SYNC_FAILS" -lt 3 ]; then
  if take_lock "$LOGDIR/.sync-lock"; then
  if (cd "$ROOT" && "$UV" run lab sync >>"$LOGDIR/sync-$TODAY.log" 2>&1); then
    touch "$LOGDIR/sync-done-$TODAY"
  else
    echo $((SYNC_FAILS + 1)) >"$LOGDIR/sync-fail-$TODAY"
  fi
  drop_lock "$LOGDIR/.sync-lock"
  fi
fi

# Sector weights sync, once a week (sectors rarely move): `lab sectors` -> data/kr/sectors.json,
# all-or-nothing. Best effort like the rates sync: weekly marker, 3 tries a day, own log.
WEEK=$(TZ=Asia/Seoul date +%G-W%V)
SECTORS_FAILS=$(cat "$LOGDIR/sectors-fail-$TODAY" 2>/dev/null || echo 0)
if [ ! -e "$LOGDIR/sectors-done-$WEEK" ] && [ "$SECTORS_FAILS" -lt 3 ]; then
  if take_lock "$LOGDIR/.sectors-lock"; then
  if (cd "$ROOT" && "$UV" run lab sectors >>"$LOGDIR/sectors-$TODAY.log" 2>&1); then
    touch "$LOGDIR/sectors-done-$WEEK"
  else
    echo $((SECTORS_FAILS + 1)) >"$LOGDIR/sectors-fail-$TODAY"
  fi
  drop_lock "$LOGDIR/.sectors-lock"
  fi
fi

# Weekly scorecard of the AI paper accounts (`lab weekly` -> data/logs/weekly-latest.txt): the
# first run of each ISO week, so a Monday morning has it. Best effort like the syncs above:
# weekly marker, 3 tries a day, own log; read only, it touches nothing else.
WEEKLY_FAILS=$(cat "$LOGDIR/weekly-fail-$TODAY" 2>/dev/null || echo 0)
if [ ! -e "$LOGDIR/weekly-done-$WEEK" ] && [ "$WEEKLY_FAILS" -lt 3 ]; then
  if take_lock "$LOGDIR/.weekly-lock"; then
  if (cd "$ROOT" && "$UV" run lab weekly >>"$LOGDIR/weekly-$TODAY.log" 2>&1); then
    touch "$LOGDIR/weekly-done-$WEEK"
    notify "AI 계좌 주간 성적표 — data/logs/weekly-latest.txt"
  else
    echo $((WEEKLY_FAILS + 1)) >"$LOGDIR/weekly-fail-$TODAY"
  fi
  drop_lock "$LOGDIR/.weekly-lock"
  fi
fi

PLAN_TRIES=4                                    # 1 try + at most 3 retries a day

plan() {                                        # needs PLAN_FAILS and LOG
  echo "== $(date) bot plan" >>"$LOG"
  "$UV" run lab bot plan >>"$LOG" 2>&1
  case $? in
    0) touch "$LOGDIR/plan-done-$TODAY" ;;
    3) ;;                                       # AI-3 is off
    *) echo $((PLAN_FAILS + 1)) >"$LOGDIR/plan-fail-$TODAY"
       notify "AI-3 Claude 계획 실패 — $LOG 확인" ;;
  esac
}

PLAN_FAILS=$(cat "$LOGDIR/plan-fail-$TODAY" 2>/dev/null || echo 0)
PLAN_DUE=0
[ ! -e "$LOGDIR/plan-done-$TODAY" ] && [ "$PLAN_FAILS" -lt "$PLAN_TRIES" ] && PLAN_DUE=1

if ! { [ "$DOW" -ge 2 ] && [ "$DOW" -le 6 ]; }; then
  # Sunday, Monday: nothing new to collect, but AI-2 / AI-3 may have been switched on since
  # the last score, and Monday's buying needs their pick and plan
  PICK_FAILS=$(cat "$LOGDIR/pick-fail-$TODAY" 2>/dev/null || echo 0)
  PICK_DUE=0
  [ ! -e "$LOGDIR/pick-done-$TODAY" ] && [ "$PICK_FAILS" -lt 3 ] && PICK_DUE=1
  [ "$PICK_DUE" = 1 ] || [ "$PLAN_DUE" = 1 ] || exit 0
  take_lock "$LOGDIR/.lock" || exit 0
  trap 'drop_lock "$LOGDIR/.lock"' EXIT
  LOG="$LOGDIR/kr-$TODAY.log"
  cd "$ROOT" || exit 1
  [ "$PICK_DUE" = 1 ] && pick
  [ "$PLAN_DUE" = 1 ] && plan
  exit 0
fi
DONE=0
[ -e "$LOGDIR/kr-done-$TODAY" ] && DONE=1
BOT_FAILS=$(cat "$LOGDIR/bot-fail-$TODAY" 2>/dev/null || echo 0)
BOT_DUE=0
[ ! -e "$LOGDIR/bot-done-$TODAY" ] && [ "$BOT_FAILS" -lt 3 ] && BOT_DUE=1
PICK_FAILS=$(cat "$LOGDIR/pick-fail-$TODAY" 2>/dev/null || echo 0)
PICK_DUE=0
[ ! -e "$LOGDIR/pick-done-$TODAY" ] && [ "$PICK_FAILS" -lt 3 ] && PICK_DUE=1
READ_FAILS=$(cat "$LOGDIR/reads-fail-$TODAY" 2>/dev/null || echo 0)
READ_DUE=0
[ ! -e "$LOGDIR/reads-done-$TODAY" ] && [ "$READ_FAILS" -lt 3 ] && READ_DUE=1
SURGE_FAILS=$(cat "$LOGDIR/surge-fail-$TODAY" 2>/dev/null || echo 0)
SURGE_DUE=0
[ ! -e "$LOGDIR/surge-done-$TODAY" ] && [ "$SURGE_FAILS" -lt 3 ] && SURGE_DUE=1
V5_FAILS=$(cat "$LOGDIR/v5-fail-$TODAY" 2>/dev/null || echo 0)
V5_DUE=0
[ ! -e "$LOGDIR/v5-done-$TODAY" ] && [ "$V5_FAILS" -lt 3 ] && V5_DUE=1
V6_FAILS=$(cat "$LOGDIR/v6-fail-$TODAY" 2>/dev/null || echo 0)
V6_DUE=0
[ ! -e "$LOGDIR/v6-done-$TODAY" ] && [ "$V6_FAILS" -lt 3 ] && V6_DUE=1
FAILS=$(cat "$LOGDIR/kr-fail-$TODAY" 2>/dev/null || echo 0)
if [ "$DONE" = 1 ]; then
  [ "$BOT_DUE" = 1 ] || { [ "$PICK_DUE" = 1 ] && [ -e "$LOGDIR/bot-done-$TODAY" ]; } \
    || { [ "$PLAN_DUE" = 1 ] && [ -e "$LOGDIR/bot-done-$TODAY" ]; } \
    || { [ "$SURGE_DUE" = 1 ] && [ -e "$LOGDIR/bot-done-$TODAY" ]; } \
    || { [ "$V5_DUE" = 1 ] && [ -e "$LOGDIR/bot-done-$TODAY" ]; } \
    || { [ "$V6_DUE" = 1 ] && [ -e "$LOGDIR/bot-done-$TODAY" ]; } \
    || [ "$READ_DUE" = 1 ] || exit 0
else
  [ "$FAILS" -lt 3 ] || exit 0
fi
take_lock "$LOGDIR/.lock" || exit 0     # a run is already going
trap 'drop_lock "$LOGDIR/.lock"' EXIT

LOG="$LOGDIR/kr-$TODAY.log"
cd "$ROOT" || exit 1
if [ "$DONE" = 0 ]; then
  echo "== $(date) collect" >>"$LOG"
  DAY_OK=0
  if "$UV" run lab collect --market kr >>"$LOG" 2>&1; then
    # Filing refresh is best-effort: the forward test must not depend on DART. A collect-events
    # that is already running (lock held, e.g. a long manual initial collection) exits with an
    # error -> just this logged/notified non-blocking failure path.
    echo "== $(date) collect-events" >>"$LOG"
    if "$UV" run lab collect-events --market kr >>"$LOG" 2>&1; then
      rm -f "$LOGDIR/events-fail-$TODAY"
    else
      touch "$LOGDIR/events-fail-$TODAY"    # the score needs them: asked again before it
      notify "국내 공시 수집 실패 — 가상 운용은 계속 ($LOG 확인)"
    fi
    echo "== $(date) forward" >>"$LOG"
    if "$UV" run lab forward --market kr >"$LOGDIR/forward-kr-latest.txt" 2>>"$LOG"; then
      DAY_OK=1
    fi
  fi
  if [ "$DAY_OK" = 1 ]; then
    touch "$LOGDIR/kr-done-$TODAY"
    notify "국내 일봉·가상 운용 갱신 완료 (data/logs/forward-kr-latest.txt)"
  else
    echo $((FAILS + 1)) >"$LOGDIR/kr-fail-$TODAY"
    if grep -qE "status=403|access_denied" "$LOG"; then
      notify "토스 연결 거부(403): 집 IP가 바뀐 듯 — 토스 콘솔에 새 IP 등록 필요"
    else
      notify "국내 수집 실패 — $LOG 확인"
    fi
  fi
  DONE=$DAY_OK
fi

if [ "$DONE" = 1 ] && [ "$BOT_DUE" = 1 ]; then
  if [ -e "$LOGDIR/events-fail-$TODAY" ]; then
    echo "== $(date) collect-events (again, for the score)" >>"$LOG"
    if "$UV" run lab collect-events --market kr >>"$LOG" 2>&1; then
      rm -f "$LOGDIR/events-fail-$TODAY"
    fi
  fi
  echo "== $(date) bot refresh" >>"$LOG"
  "$UV" run lab bot refresh >>"$LOG" 2>&1    # the score itself refuses missing inputs
  echo "== $(date) bot score" >>"$LOG"
  if "$UV" run lab bot score >>"$LOG" 2>&1; then
    touch "$LOGDIR/bot-done-$TODAY"
  else
    echo $((BOT_FAILS + 1)) >"$LOGDIR/bot-fail-$TODAY"
    notify "AI 계좌 점수 실패 — $LOG 확인"
  fi
fi

# AI-4 ranking: right after the score, before the pick, because it buys at 09:01 from this file.
# Best effort: own marker, 3 tries a day, own log; a failure is not notified and blocks nothing.
if [ "$SURGE_DUE" = 1 ] && [ -e "$LOGDIR/bot-done-$TODAY" ]; then
  echo "== $(date) bot surge" >>"$LOGDIR/surge-$TODAY.log"
  if "$UV" run lab bot surge >>"$LOGDIR/surge-$TODAY.log" 2>&1; then
    touch "$LOGDIR/surge-done-$TODAY"
  else
    echo $((SURGE_FAILS + 1)) >"$LOGDIR/surge-fail-$TODAY"
  fi
fi

if [ "$PICK_DUE" = 1 ] && [ -e "$LOGDIR/bot-done-$TODAY" ]; then
  pick
fi

if [ "$DONE" = 1 ] && [ "$READ_DUE" = 1 ]; then
  echo "== $(date) filings-read" >>"$LOG"
  if "$UV" run lab filings-read >>"$LOG" 2>&1; then
    touch "$LOGDIR/reads-done-$TODAY"
  else
    echo $((READ_FAILS + 1)) >"$LOGDIR/reads-fail-$TODAY"
  fi
fi

if [ "$PLAN_DUE" = 1 ] && [ -e "$LOGDIR/bot-done-$TODAY" ]; then
  plan
fi

# V5 forward record (record only; nothing reads it): after the score, last, so it can never
# delay a pick or plan. Best effort: own marker, 3 tries a day, own log; a failure is not
# notified and touches nothing above.
if [ "$V5_DUE" = 1 ] && [ -e "$LOGDIR/bot-done-$TODAY" ]; then
  echo "== $(date) v5-record" >>"$LOGDIR/v5-$TODAY.log"
  if "$UV" run lab v5-record >>"$LOGDIR/v5-$TODAY.log" 2>&1; then
    touch "$LOGDIR/v5-done-$TODAY"
  else
    echo $((V5_FAILS + 1)) >"$LOGDIR/v5-fail-$TODAY"
  fi
fi

# V6 forward record (record only; nothing reads it): after V5, same rules: own marker, 3 tries a
# day, own log; a failure is not notified and touches nothing above.
if [ "$V6_DUE" = 1 ] && [ -e "$LOGDIR/bot-done-$TODAY" ]; then
  echo "== $(date) v6-record" >>"$LOGDIR/v6-$TODAY.log"
  if "$UV" run lab v6-record >>"$LOGDIR/v6-$TODAY.log" 2>&1; then
    touch "$LOGDIR/v6-done-$TODAY"
  else
    echo $((V6_FAILS + 1)) >"$LOGDIR/v6-fail-$TODAY"
  fi
fi
