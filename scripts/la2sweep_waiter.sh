#!/bin/bash
# §30 waiter: LA2 entropy sweep, VALIDATION ONLY (prepared 2026-12-11 by Claude; STARTED BY THE USER). docs/beat_plan.md §30.
# Takes the shared GPU lock logs/.cwse13b_waiter.lock (blocking); starts when the queue holds none of the user's jobs. One PBS job at a
# time on the fixed slice (run_la2sweep.pbs): all G jobs first (3 LLMs x TriviaQA, SciQ), then all R jobs. A finished cell is skipped.
# Each job is submitted only if it can end by the deadline 2026-12-15 23:59:59 IST (walltime G 3 h, R 8 h); otherwise it is SKIPPED
# (logged) and the waiter goes on. OOM: retry after 15 min, up to 3 retries; any other failure is logged as FAILED (outputs and logs
# kept) and the waiter goes on to the next cell. The access log must not change (else STOP).
# At the end (CPU): scripts/la2sweep_table.py -> docs/la2_sweep.md / .json (it also runs on a partial sweep).
#
#   cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
#   nohup setsid bash scripts/la2sweep_waiter.sh > logs/la2sweep_waiter.nohup 2>&1 < /dev/null &
#   bash scripts/la2sweep_waiter.sh --check      # guards for all 60 conditions + the plan; submits nothing
set -u -o pipefail
PROJ="${LA2_PROJ:-/Data4/da_25201811/M.Tech Project/TrackLGD}"
cd "$PROJ" || exit 1
MODE=run; [ "${1:-}" = --check ] && MODE=check
LOGDIR="${LA2_LOGDIR:-logs}"
QSUB="${LA2_QSUB:-qsub}"; QSTAT="${LA2_QSTAT:-qstat}"; QSELECT="${LA2_QSELECT:-qselect}"
OOM_WAIT="${LA2_OOM_WAIT:-900}"; OOM_RETRIES=3
DEADLINE="${LA2_DEADLINE:-$(date -d '2026-12-15 23:59:59 +0530' +%s)}"
ACCESS=docs/fresh_test_ids/access_log.jsonl
PJ=run_la2sweep.pbs
WT_G=03:00:00; WT_R=08:00:00
LLMS="llama2-7b-chat mistral-7b-instruct qwen2-7b-instruct"
mkdir -p "$LOGDIR"
LOG="$LOGDIR/la2sweep_waiter_$(date +%Y%m%d_%H%M%S).log"

log() { echo "$(date '+%F %T') $*" | tee -a "$LOG" >&2; }
die() { log "STOPPED: $*"; exit 1; }
exec 6> "$LOGDIR/.la2sweep_instance.lock"
flock -n 6 || { echo "another la2sweep_waiter is running or waiting" >&2; exit 1; }
exec 7>> "$LOGDIR/.cwse13b_waiter.lock"
log "§30 LA2 sweep waiter started (pid $$; mode $MODE); log $LOG; deadline $(date -d @$DEADLINE '+%F %T %Z')"
if [ $MODE = check ]; then
  if flock -n 7; then log "lock $LOGDIR/.cwse13b_waiter.lock: free now"; else log "lock $LOGDIR/.cwse13b_waiter.lock: HELD; a real start waits here"; fi
else
  flock -n 7 || { log "waiting for the lock $LOGDIR/.cwse13b_waiter.lock"; flock 7; }
  log "lock acquired"
fi
source /apps/compilers/anaconda3/etc/profile.d/conda.sh && conda activate tracklgd || die "conda activate tracklgd failed"
export OMP_NUM_THREADS=2 PYTHONPATH="$PROJ"

qattr() { "$QSTAT" -x -f "$1" 2>/dev/null | awk -F' = ' -v k="$2" '$1 ~ "^ *"k"$" {print $2}'; }
my_jobs() { "$QSELECT" -u "$USER" -s QRHE 2>/dev/null | wc -l; }
wait_queue_empty() {
  local n; n=$(my_jobs); [ "$n" = 0 ] && return 0
  log "waiting: $n PBS job(s) of $USER queued/running; polling every 5 min"
  while [ "$(my_jobs)" != 0 ]; do sleep 300; done
  log "queue empty"
}
wait_job() {
  local id="$1" name="$2" st fails=0
  log "waiting for $name ($id)"
  while :; do
    st=$(qattr "$id" job_state)
    if [ -z "$st" ]; then fails=$((fails + 1)); [ $fails -ge 20 ] && die "qstat cannot see $name ($id) (20 tries)"
    else fails=0; [ "$st" = F ] && break; fi
    sleep 120
  done
  local es; es=$(qattr "$id" Exit_status)
  log "$name ($id) finished: Exit_status ${es:-none}"
  [ "${es:-x}" = 0 ]
}
is_oom() { grep -qs "CUDA out of memory" "$LOGDIR"/la2_*_"${1%%.*}"*.err; }
secs() { local h m s; IFS=: read -r h m s <<< "$1"; echo $(( 10#$h * 3600 + 10#$m * 60 + 10#$s )); }
in_time() { [ $(( $(date +%s) + $(secs "$1") )) -le "$DEADLINE" ]; }

N0=$(wc -l < "$ACCESS")
log "access log $ACCESS: $N0 lines (must be unchanged)"
for gr in g r; do for P in $LLMS; do for ds in triviaqa sciq; do
  DRY=1 LLM="$P" DATASET="$ds" GRAPH="$gr" bash "$PJ" >> "$LOG" 2>&1 || die "guard fails for $P $ds $gr (see $LOG)"
done; done; done
log "guards: all 60 conditions OK ($(grep -c '^guard OK' "$LOG") lines)"
[ $MODE = check ] && log "queue now: $(my_jobs) job(s) of $USER" || wait_queue_empty

SKIPPED=0; FAILED=0
for gr in g r; do
  wt=$WT_G; [ $gr = r ] && wt=$WT_R
  for P in $LLMS; do for ds in triviaqa sciq; do
    name="$P $ds ${gr^^}: 5 conditions x 5 seeds + eval_val + diagnostics"
    if python -m src.plus.la2sweep status "$P" "$ds" "$gr" >> "$LOG" 2>&1; then log "$name: already done, skipped"; continue; fi
    if ! in_time "$wt"; then log "$name: SKIPPED (now + $wt would end after the deadline)"; SKIPPED=$((SKIPPED + 1)); continue; fi
    if [ $MODE = check ]; then log "$name: would be submitted: $QSUB -l walltime=$wt -v \"LLM=$P,DATASET=$ds,GRAPH=$gr\" $PJ"; continue; fi
    try=0
    while :; do
      wait_queue_empty
      id=$("$QSUB" -l "walltime=$wt" -v "LLM=$P,DATASET=$ds,GRAPH=$gr" "$PJ") || die "qsub failed for $name"
      log "submitted $name: $id"
      wait_job "$id" "$name" && break
      if ! is_oom "$id"; then log "$name ($id): FAILED (not OOM; see logs/la2_${P}_${ds}_${gr}_${id%%.*}*.out / .err); kept, reported; next cell"; FAILED=$((FAILED + 1)); break; fi
      if [ $try -ge $OOM_RETRIES ]; then log "$name ($id): FAILED (CUDA out of memory after $OOM_RETRIES retries); next cell"; FAILED=$((FAILED + 1)); break; fi
      try=$((try + 1))
      log "$name ($id): CUDA out of memory; retry $try/$OOM_RETRIES in $((OOM_WAIT / 60)) min (finished seeds are skipped)"
      sleep "$OOM_WAIT"
      in_time "$wt" || { log "$name: retry SKIPPED (deadline)"; SKIPPED=$((SKIPPED + 1)); break; }
    done
    python -m src.plus.la2sweep status "$P" "$ds" "$gr" >> "$LOG" 2>&1 && log "$name: done" || log "$name: NOT complete (see its logs)"
  done; done
done
N1=$(wc -l < "$ACCESS")
[ "$N1" = "$N0" ] || die "the access log changed ($N0 -> $N1 lines): check it now"
log "access log unchanged ($N1 lines)"
if [ $MODE = check ]; then log "TB table docs/la2_sweep.md: would run (CPU)"; log "ALL DONE (--check): nothing submitted"; exit 0; fi
python scripts/la2sweep_table.py >> "$LOG" 2>&1 || die "scripts/la2sweep_table.py failed (see $LOG)"
log "ALL DONE: docs/la2_sweep.md / .json ($FAILED cell(s) failed, $SKIPPED skipped for the deadline)"
