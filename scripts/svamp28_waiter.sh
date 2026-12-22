#!/bin/bash
# §28.13 waiter: SVAMP Part B TRAINING ONLY on number_eq labels (prepared 2026-11-30 by Claude; STARTED BY THE USER). docs/beat_plan.md
# §28.B, §28.13. Post-hoc (number_eq relabelling; test results under the first-number rule were already seen).
# Takes the shared GPU lock logs/.cwse13b_waiter.lock (blocking; the §28 Part A waiter uses the same lock) and holds it while it runs.
# Starts when the PBS queue holds none of the user's jobs. Then, one PBS job at a time on the fixed slice: 13B (probes + G + eval_val),
# then 7B. An LLM whose number_eq training is complete is skipped. Disk gate before each submit: >= 5.5 GiB free on /Data4 (§28.13).
# OOM: retry after 15 min, up to 3 retries; any other error STOPS. NO TEST is opened or scored: the access log must keep its line count
# (checked at the end; a change STOPS the waiter). Scoring waits for the user's blind check (python -m src.plus.svamp28 blindcheck).
# Log logs/svamp28_waiter_<start>.log; last line "ALL DONE: ..." or "STOPPED: ...".
#
#   cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
#   nohup setsid bash scripts/svamp28_waiter.sh > logs/svamp28_waiter.nohup 2>&1 < /dev/null &
#   bash scripts/svamp28_waiter.sh --check      # dry run: guard + config resolution per step, gates; submits nothing
set -u -o pipefail
PROJ="${SVAMP28_PROJ:-/Data4/da_25201811/M.Tech Project/TrackLGD}"
cd "$PROJ" || exit 1
MODE=run; [ "${1:-}" = --check ] && MODE=check
LOGDIR="${SVAMP28_LOGDIR:-logs}"
QSUB="${SVAMP28_QSUB:-qsub}"; QSTAT="${SVAMP28_QSTAT:-qstat}"; QSELECT="${SVAMP28_QSELECT:-qselect}"
OOM_WAIT="${SVAMP28_OOM_WAIT:-900}"; OOM_RETRIES=3
MIN_FREE_GIB="${SVAMP28_MIN_FREE_GIB:-5.5}"
ACCESS=docs/fresh_test_ids/access_log.jsonl
PJ=run_svamp28.pbs
WT=02:00:00
mkdir -p "$LOGDIR"
LOG="$LOGDIR/svamp28_waiter_$(date +%Y%m%d_%H%M%S).log"

log() { echo "$(date '+%F %T') $*" | tee -a "$LOG" >&2; }
die() { log "STOPPED: $*"; exit 1; }
exec 6> "$LOGDIR/.svamp28_instance.lock"
flock -n 6 || { echo "another svamp28_waiter is running or waiting" >&2; exit 1; }
exec 7>> "$LOGDIR/.cwse13b_waiter.lock"          # the shared GPU lock (§25b / §28 Part A / §28.13)
log "§28.13 SVAMP Part B training waiter started (pid $$; mode $MODE); log $LOG"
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
    sleep 60
  done
  local es; es=$(qattr "$id" Exit_status)
  log "$name ($id) finished: Exit_status ${es:-none}"
  [ "${es:-x}" = 0 ]
}
is_oom() { grep -qs "CUDA out of memory" "$LOGDIR"/svamp28_*_"${1%%.*}"*.err; }
free_gib() { df -B1 --output=avail "$PROJ" | tail -1 | awk '{printf "%.2f", $1 / 2^30}'; }
disk_ok() { awk -v f="$(free_gib)" -v m="$MIN_FREE_GIB" 'BEGIN { exit !(f + 0 >= m + 0) }'; }
done_llm() { python -m src.plus.svamp28 status "$1" >> "$LOG" 2>&1; }

N0=$(wc -l < "$ACCESS")
log "access log $ACCESS: $N0 lines (must be unchanged at the end)"
log "disk: $(free_gib) GiB free on /Data4 (gate >= $MIN_FREE_GIB GiB before each submit; Part B writes ~0.11 GB)"
for f in "$PJ" src/plus/svamp28.py configs/experiments/cwse13b.yaml configs/experiments/cwse7r.yaml; do [ -s "$f" ] || die "missing $f"; done
for llm in 13B 7B; do
  DRY=1 LLM="$llm" bash "$PJ" >> "$LOG" 2>&1 || die "$llm: the dry run (guard + config) fails; see $LOG"
  log "$llm: dry run OK (guard + config resolution; see the 'guard OK' lines in $LOG)"
done
[ $MODE = check ] && log "queue now: $(my_jobs) job(s) of $USER" || wait_queue_empty

for llm in 13B 7B; do
  name="$llm SVAMP number_eq training (probes + G 5 seeds + eval_val)"
  if done_llm "$llm"; then log "$name: already done, skipped"; continue; fi
  disk_ok || die "$name needs >= $MIN_FREE_GIB GiB free on /Data4 (has $(free_gib) GiB); nothing submitted"
  log "$name: disk ok ($(free_gib) GiB free)"
  if [ $MODE = check ]; then log "$name: would be submitted: $QSUB -l walltime=$WT -v \"LLM=$llm,STAGES=probes train\" $PJ"; continue; fi
  try=0
  while :; do
    wait_queue_empty
    id=$("$QSUB" -l "walltime=$WT" -v "LLM=$llm,STAGES=probes train" "$PJ") || die "qsub failed for $name"
    log "submitted $name: $id"
    wait_job "$id" "$name" && break
    is_oom "$id" || die "$name ($id) did not exit 0 (see logs/svamp28_${llm}_${id%%.*}*.out and .err)"
    [ $try -lt $OOM_RETRIES ] || die "$name ($id): CUDA out of memory again after $OOM_RETRIES retries"
    try=$((try + 1))
    log "$name ($id): CUDA out of memory; retry $try/$OOM_RETRIES in $((OOM_WAIT / 60)) min"
    sleep "$OOM_WAIT"
  done
  done_llm "$llm" || die "$name finished with exit 0 but its result check fails"
  log "$name: done"
done
N1=$(wc -l < "$ACCESS")
[ "$N1" = "$N0" ] || die "the access log changed ($N0 -> $N1 lines): a test was opened; check it now"
log "access log unchanged ($N1 lines): no test opened"
if [ $MODE = check ]; then log "ALL DONE (--check): nothing submitted"; exit 0; fi
log "ALL DONE: 13B and 7B number_eq training (validation only). TEST SCORING HELD until the blind check (python -m src.plus.svamp28 blindcheck; PASS >= 45/50)"
