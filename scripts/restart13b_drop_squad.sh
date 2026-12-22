#!/bin/bash
# §25b.6 AMENDMENT 6 (2026-11-25): drop 13B SQuAD WITHOUT editing the running 13B waiter. RUN BY THE USER (prepared by Claude).
#   1. waits until the running scripts/cwse13b_waiter.sh is at a safe point: waiting for a PBS job (or in an OOM-retry pause), never
#      in a CPU step; then stops the waiter (its process group). A queued / running PBS job is NOT touched, except a 13B SQuAD DEV
#      job (it would only exist if the waiter had already reached SQuAD), which is deleted (qdel) as amendment 6 drops SQuAD.
#   2. waits until none of the user's PBS jobs is queued / running (the restarted waiter then skips every finished step, so no
#      step is submitted twice);
#   3. while no waiter runs: the table text for the missing dataset (scripts/cwse13b_table.py, MISSING; text only) -> amendment 6;
#   4. restarts the 13B waiter with CWSE13B_DEADLINE = 2026-11-25 19:36:00 IST (the amendment time): its §25b.5 guard then drops
#      SQuAD before any SQuAD job is submitted; the 13B SQuAD seal is never opened;
#   5. once the restarted waiter holds logs/.cwse13b_waiter.lock, starts the §26 waiter (it waits for that lock) unless --no-nq26.
#
#   cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
#   nohup setsid bash scripts/restart13b_drop_squad.sh > logs/restart13b.nohup 2>&1 < /dev/null &
#   bash scripts/restart13b_drop_squad.sh --check     # prints the state and what it would do; changes nothing
set -u -o pipefail
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
cd "$PROJ" || exit 1
MODE=run; START26=1
for a in "$@"; do case "$a" in --check) MODE=check ;; --no-nq26) START26=0 ;; esac; done
A6="2026-11-25 19:36:00 +0530"
A6_EPOCH=$(date -d "$A6" +%s)
mkdir -p logs
LOG="logs/restart13b_$(date +%Y%m%d_%H%M%S).log"
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG" >&2; }
die() { log "STOPPED: $*"; exit 1; }
my_jobs() { qselect -u "$USER" -s QRHE 2>/dev/null | wc -l; }
waiter_pid() { pgrep -f '^bash scripts/cwse13b_waiter.sh$' | head -1; }
waiter_log() {   # the log of the running waiter (first line names its pid)
  local f; for f in $(ls -t logs/cwse13b_waiter_2*.log 2>/dev/null); do head -1 "$f" | grep -q "(pid $1; mode run)" && { echo "$f"; return; }; done; }
safe_line() {   # 0 if the last log line is a wait on a PBS job, the queue, or an OOM-retry pause
  echo "$1" | grep -Eq ' waiting for .* \([0-9]+\.[A-Za-z0-9.-]+\)$| waiting: [0-9]+ PBS job| CUDA out of memory \(see its \.err\); retry '; }

log "§25b.6 restart helper (mode $MODE); log $LOG"
pid=$(waiter_pid)
if [ -n "$pid" ]; then
  wl=$(waiter_log "$pid"); [ -n "$wl" ] || die "running waiter pid $pid has no log"
  log "13B waiter running: pid $pid, log $wl; last line: $(tail -1 "$wl")"
  if [ $MODE = check ]; then
    safe_line "$(tail -1 "$wl")" && log "--check: safe point NOW (would stop it now)" || log "--check: not at a safe point now (would wait)"
    log "--check: then wait for $(my_jobs) queued/running PBS job(s), set the table text, restart with CWSE13B_DEADLINE=$A6_EPOCH ($A6)"
    exit 0
  fi
  while :; do
    last=$(tail -1 "$wl")
    if safe_line "$last"; then
      kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid"
      for _ in $(seq 60); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
      kill -0 "$pid" 2>/dev/null && { kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid"; sleep 2; }
      kill -0 "$pid" 2>/dev/null && die "could not stop pid $pid"
      log "stopped the 13B waiter (pid $pid) at: $last"
      echo "$(date '+%F %T') STOPPED BY scripts/restart13b_drop_squad.sh (§25b.6 amendment 6: restart without SQuAD)" >> "$wl"
      break
    fi
    pid2=$(waiter_pid); [ "$pid2" = "$pid" ] || { log "the waiter ended by itself: $(tail -1 "$wl")"; break; }
    sleep 20
  done
  sq=$(tail -3 "$wl" | grep -Eo 'waiting for DG squad.* \(([0-9]+\.[A-Za-z0-9.-]+)\)$' | grep -Eo '\([0-9]+\.[A-Za-z0-9.-]+\)$' | tr -d '()')
  if [ -n "$sq" ]; then log "deleting the 13B SQuAD DEV job $sq (amendment 6)"; qdel "$sq" || log "qdel $sq failed (finished already?)"; fi
else
  log "no 13B waiter is running"
  [ $MODE = check ] && { log "--check: would set the table text and restart with CWSE13B_DEADLINE=$A6_EPOCH ($A6)"; exit 0; }
fi
n=$(my_jobs)
if [ "$n" != 0 ]; then
  log "waiting until none of $USER's PBS jobs is queued/running ($n now; the waiter's job finishes untouched); polling every 60 s"
  while [ "$(my_jobs)" != 0 ]; do sleep 60; done
fi
log "queue empty"
python3 - <<'EOF' >> "$LOG" 2>&1 || die "table text update failed"
from pathlib import Path
p = Path("scripts/cwse13b_table.py"); t = p.read_text()
old = ('MISSING = ("not run: compute cost (§25b.5: 13B SQuAD was not finished by the declared deadline 2026-11-30 23:59 IST, "\n'
       '           "so its sealed test was never opened)")')
new = ('MISSING = ("not run: compute cost (§25b.6, amendment 6 of 2026-11-25: 13B SQuAD was dropped before any 13B sealed result "\n'
       '           "was seen, to free GPU time for §26; its sealed test was never opened)")')
if new in t:
    print("table text: already amendment 6")
else:
    assert t.count(old) == 1, "MISSING text not found"
    p.write_text(t.replace(old, new)); print("table text: set to amendment 6")
EOF
log "$(tail -1 "$LOG")"
CWSE13B_DEADLINE="$A6_EPOCH" nohup setsid bash scripts/cwse13b_waiter.sh > logs/cwse13b_waiter.nohup 2>&1 < /dev/null &
log "restarted the 13B waiter with CWSE13B_DEADLINE=$A6_EPOCH ($A6)"
for _ in $(seq 90); do
  sleep 10
  nl=$(ls -t logs/cwse13b_waiter_2*.log | head -1)
  grep -q "lock acquired" "$nl" 2>/dev/null && break
  grep -q "STOPPED:" "$nl" 2>/dev/null && die "the restarted 13B waiter STOPPED: $(tail -2 "$nl" | head -1); §26 NOT started"
done
grep -q "lock acquired" "$nl" || die "the restarted 13B waiter did not take its lock within 15 min ($nl); §26 NOT started"
log "the restarted 13B waiter holds its lock ($nl)"
if [ $START26 = 1 ]; then
  nohup setsid bash scripts/nq26_waiter.sh > logs/nq26_waiter.nohup 2>&1 < /dev/null &
  sleep 15
  log "started the §26 waiter: $(ls -t logs/nq26_waiter_2*.log 2>/dev/null | head -1) ($(tail -1 "$(ls -t logs/nq26_waiter_2*.log | head -1)" 2>/dev/null))"
fi
log "done"
