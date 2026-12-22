#!/bin/bash
# §28.14 waiter: SVAMP Part B SCORING, once per configuration (prepared 2026-11-30 by Claude; STARTED BY THE USER). docs/beat_plan.md §28.B,
# §28.13, §28.14. Post-hoc (number_eq relabelling; test results under the first-number rule were already seen).
# Takes the shared GPU lock logs/.cwse13b_waiter.lock (blocking). Before anything: the blind check PASSES (recomputed), the two seal copies
# match svamp_cwse.json, their UNSEAL lines are in docs/beat_plan.md, both number_eq trainings are done, and the CPU dry runs pass.
# Then, when the queue holds none of the user's jobs, one PBS job at a time: 13B scoring, then 7B scoring (run_svamp28_score.pbs; G and the
# three probes; an LLM already scored is skipped). Each scored LLM must add exactly 2 access-log lines. Finally (CPU) the table
# scripts/svamp28_table.py -> docs/svamp_posthoc.md / .json. OOM: retry after 15 min, up to 3 retries; any other error STOPS.
# Log logs/svamp28_score_waiter_<start>.log; last line "ALL DONE: ..." or "STOPPED: ...".
#
#   cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
#   nohup setsid bash scripts/svamp28_score_waiter.sh > logs/svamp28_score_waiter.nohup 2>&1 < /dev/null &
#   bash scripts/svamp28_score_waiter.sh --check      # all checks + dry runs; submits nothing, opens nothing
set -u -o pipefail
PROJ="${SVAMP28_PROJ:-/Data4/da_25201811/M.Tech Project/TrackLGD}"
cd "$PROJ" || exit 1
MODE=run; [ "${1:-}" = --check ] && MODE=check
LOGDIR="${SVAMP28_LOGDIR:-logs}"
QSUB="${SVAMP28_QSUB:-qsub}"; QSTAT="${SVAMP28_QSTAT:-qstat}"; QSELECT="${SVAMP28_QSELECT:-qselect}"
OOM_WAIT="${SVAMP28_OOM_WAIT:-900}"; OOM_RETRIES=3
MIN_FREE_GIB="${SVAMP28_MIN_FREE_GIB:-2}"
ACCESS=docs/fresh_test_ids/access_log.jsonl
PLAN=docs/beat_plan.md
PJ=run_svamp28_score.pbs
WT=01:00:00
mkdir -p "$LOGDIR"
LOG="$LOGDIR/svamp28_score_waiter_$(date +%Y%m%d_%H%M%S).log"

log() { echo "$(date '+%F %T') $*" | tee -a "$LOG" >&2; }
die() { log "STOPPED: $*"; exit 1; }
exec 6> "$LOGDIR/.svamp28_score_instance.lock"
flock -n 6 || { echo "another svamp28_score_waiter is running or waiting" >&2; exit 1; }
exec 7>> "$LOGDIR/.cwse13b_waiter.lock"          # the shared GPU lock (§25b / §28 Part A / §28.13 / §28.14)
log "§28.14 SVAMP Part B scoring waiter started (pid $$; mode $MODE); log $LOG"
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
is_oom() { grep -qs "CUDA out of memory" "$LOGDIR"/svamp28s_*_"${1%%.*}"*.err; }
free_gib() { df -B1 --output=avail "$PROJ" | tail -1 | awk '{printf "%.2f", $1 / 2^30}'; }
disk_ok() { awk -v f="$(free_gib)" -v m="$MIN_FREE_GIB" 'BEGIN { exit !(f + 0 >= m + 0) }'; }
outs() {   # the two score outputs of an LLM
  case "$1" in
    13B) echo "outputs/llama2-13b-chat/svamp/cwse_g_eq/eval/svamp_cwse13b_eq28/summary.json outputs/llama2-13b-chat/svamp/cwse_probes_eq/plus_probes/cwse13b_eq28/summary_test.json" ;;
    7B)  echo "outputs/llama2-7b-chat/svamp/cwse7r_g_eq/eval/svamp_cwse7r_eq28/summary.json outputs/llama2-7b-chat/svamp/cwse7r_probes_eq/plus_probes/cwse7r_eq28/summary_test.json" ;;
  esac
}
n_out() { local n=0 f; for f in $(outs "$1"); do [ -s "$f" ] && n=$((n + 1)); done; echo $n; }

# ---------------- checks (CPU; nothing opened)
python -m src.plus.svamp28 blindcheck >> "$LOG" 2>&1 || die "the blind check does not PASS (see $LOG): nothing is scored"
log "blind check: PASS ($(grep -o 'agrees with the user on [0-9]*/[0-9]*' "$LOG" | tail -1))"
python -m src.plus.svamp28 seals --check >> "$LOG" 2>&1 || die "the seal copies svamp_cwse13b_eq28 / svamp_cwse7r_eq28 do not match svamp_cwse.json"
for s in svamp_cwse13b_eq28 svamp_cwse7r_eq28; do
  [ "$(grep -c "^UNSEAL $s [0-9a-f]\{16\}$" "$PLAN")" = 1 ] || die "$PLAN must hold exactly one line UNSEAL $s <sha16> (§28.7)"
done
log "seals + UNSEAL lines (§28.7): ok"
for llm in 13B 7B; do
  python -m src.plus.svamp28 status "$llm" >> "$LOG" 2>&1 || die "$llm number_eq training is not done"
  if [ "$(n_out $llm)" = 2 ]; then log "$llm: already scored"; continue; fi
  [ "$(n_out $llm)" = 0 ] || die "$llm: ONE of its two score outputs exists (a partial scoring): check it by hand; nothing submitted"
  DRY=1 LLM="$llm" bash "$PJ" >> "$LOG" 2>&1 || die "$llm: the scoring dry run fails; see $LOG"
  log "$llm: dry run OK ($(grep -c "scorecheck OK $llm" "$LOG") scorecheck OK lines)"
done
N0=$(wc -l < "$ACCESS")
log "access log $ACCESS: $N0 lines; disk $(free_gib) GiB free"
[ $MODE = check ] && log "queue now: $(my_jobs) job(s) of $USER" || wait_queue_empty

# ---------------- scoring, one job at a time
for llm in 13B 7B; do
  fs=cwse13b_eq28; [ "$llm" = 7B ] && fs=cwse7r_eq28
  name="$llm SVAMP number_eq scoring (G + SAPLMA, linear_last, linear_mean; fresh set $fs)"
  if [ "$(n_out $llm)" = 2 ]; then log "$name: already done, skipped"; continue; fi
  disk_ok || die "$name needs >= $MIN_FREE_GIB GiB free (has $(free_gib) GiB); nothing submitted"
  if [ $MODE = check ]; then log "$name: would be submitted: $QSUB -l walltime=$WT -v \"LLM=$llm\" $PJ"; continue; fi
  a0=$(wc -l < "$ACCESS"); try=0
  while :; do
    wait_queue_empty
    id=$("$QSUB" -l "walltime=$WT" -v "LLM=$llm" "$PJ") || die "qsub failed for $name"
    log "submitted $name: $id"
    wait_job "$id" "$name" && break
    is_oom "$id" || die "$name ($id) did not exit 0 (see logs/svamp28s_${llm}_${id%%.*}*.out and .err)"
    [ $try -lt $OOM_RETRIES ] || die "$name ($id): CUDA out of memory again after $OOM_RETRIES retries"
    try=$((try + 1))
    log "$name ($id): CUDA out of memory; retry $try/$OOM_RETRIES in $((OOM_WAIT / 60)) min (a finished part is skipped)"
    sleep "$OOM_WAIT"
  done
  [ "$(n_out $llm)" = 2 ] || die "$name finished with exit 0 but its two outputs are not both there"
  a1=$(wc -l < "$ACCESS")
  [ $((a1 - a0)) = 2 ] || log "NOTE: $name added $((a1 - a0)) access-log lines (expected 2; an OOM retry re-opens the seal for the unfinished part)"
  log "$name: done (access log $a0 -> $a1)"
done
if [ $MODE = check ]; then log "TB table docs/svamp_posthoc.md: would run (CPU)"; log "ALL DONE (--check): nothing submitted, nothing opened"; exit 0; fi
python scripts/svamp28_table.py >> "$LOG" 2>&1 || die "scripts/svamp28_table.py failed (see $LOG)"
log "access log $N0 -> $(wc -l < "$ACCESS") lines"
log "ALL DONE: docs/svamp_posthoc.md / .json (post-hoc (number_eq relabelling; test results under the first-number rule were already seen))"
