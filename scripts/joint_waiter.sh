#!/bin/bash
# §24 KILL TEST waiter (prepared 2026-11-23 by Claude; STARTED BY THE USER). docs/beat_plan.md §24. VALIDATION ONLY.
# Starts when the PBS queue holds none of the user's jobs; then per LLM (Qwen2, Llama-2, Mistral) and TruthfulQA fold 0-4 one
# run_joint.pbs job (JOINT 5 seeds + joint SAPLMA), one at a time; stops at the first error; finished runs are skipped; then
# scripts/joint_table.py -> docs/joint_killtest.md (PASS / FAIL). Every qsub -v value is ONE quoted argument (submit()).
#
#   cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
#   nohup setsid bash scripts/joint_waiter.sh > logs/joint_waiter.nohup 2>&1 < /dev/null &
#   bash scripts/joint_waiter.sh --check      # step list only; submits nothing
set -u -o pipefail
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
cd "$PROJ" || exit 1
MODE=run
case "${1:-}" in --check) MODE=check ;; --argv-test) MODE=argvtest ;; esac
CHECK_ONLY=0; [ $MODE = check ] && CHECK_ONLY=1
LOGDIR="${JOINT_LOGDIR:-logs}"
QSUB="${JOINT_QSUB:-qsub}"                       # tests replace qsub by a stub that records its argv
mkdir -p "$LOGDIR"
LOG="$LOGDIR/joint_waiter_$(date +%Y%m%d_%H%M%S).log"
O=outputs
PRESETS="qwen2-7b-instruct llama2-7b-chat mistral-7b-instruct"

log() { echo "$(date '+%F %T') $*" | tee -a "$LOG" >&2; }
die() { log "STOPPED: $*"; log "nothing after this step was run; fix the cause and start the waiter again (finished runs are skipped)"; exit 1; }
run() { log "RUN: $*"; "$@" >> "$LOG" 2>&1; local rc=$?; [ $rc -eq 0 ] || die "exit $rc from: $*"; }
py() { python -c "$1" >> "$LOG" 2>&1; }
submit() {   # submit <pbs script> <walltime> <-v value>: the -v value is ONE argument (it may hold spaces)
  local pbs="$1" wt="$2" vars="$3"
  "$QSUB" -l "walltime=$wt" -v "$vars" "$pbs"
}
if [ $MODE = argvtest ]; then   # test hook: one submission through submit() with a TruthfulQA-style value (QSUB is a stub)
  submit run_joint.pbs 00:10:00 "LLM=qwen2-7b-instruct,FOLD=0,FOLDS=0 1 2 3 4,EXTRA_OVERRIDES=graph.token_scope=answer dataset.split.mode=cv"
  exit $?
fi
exec 7> "$LOGDIR/.joint_waiter.lock"
flock -n 7 || { echo "another joint_waiter is running" >&2; exit 1; }
log "§24 joint waiter started (pid $$; mode $MODE); log $LOG"
source /apps/compilers/anaconda3/etc/profile.d/conda.sh && conda activate tracklgd || die "conda activate tracklgd failed"
export HF_HOME="$PROJ/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONPATH="$PROJ"

qattr() { qstat -x -f "$1" 2>/dev/null | awk -F' = ' -v k="$2" '$1 ~ "^ *"k"$" {print $2}'; }
my_jobs() { qselect -u "$USER" -s QRHE 2>/dev/null | wc -l; }
wait_queue_empty() {
  local n; n=$(my_jobs); [ "$n" = 0 ] && return 0
  log "waiting: $n PBS job(s) of $USER queued/running; polling every 5 min"
  while [ "$(my_jobs)" != 0 ]; do sleep 300; done
  log "queue empty"
}
wait_job() {
  local id="$1" name="$2" poll="$3" st fails=0
  log "waiting for $name ($id)"
  while :; do
    st=$(qattr "$id" job_state)
    if [ -z "$st" ]; then fails=$((fails + 1)); [ $fails -ge 20 ] && die "qstat cannot see $name ($id) (20 tries)"
    else fails=0; [ "$st" = F ] && break; fi
    sleep "$poll"
  done
  local es; es=$(qattr "$id" Exit_status)
  log "$name ($id) finished: Exit_status ${es:-none}"
  [ "${es:-x}" = 0 ] || die "$name ($id) did not exit 0 (see logs/joint_*${id%%.*}*.out and .err)"
}
free_gb() { df -BG --output=avail "$PROJ" | tail -1 | tr -dc 0-9; }
job() {   # job <name> <poll s> <done check> <pbs script> <walltime> <-v value>
  local name="$1" poll="$2" chk="$3" pbs="$4" wt="$5" vars="$6"
  if py "$chk"; then log "$name: already done, skipped"; return 0; fi
  [ "$(free_gb)" -ge 2 ] || die "$name: less than 2 GB free"
  [ $CHECK_ONLY = 1 ] && { log "$name: would be submitted ($pbs; -v \"$vars\")"; return 0; }
  wait_queue_empty
  local id; id=$(submit "$pbs" "$wt" "$vars") || die "qsub failed for $name"
  log "submitted $name: $id"
  wait_job "$id" "$name" "$poll"
  py "$chk" || die "$name finished with exit 0 but its result check fails"
  log "$name: done"
}
cpu() {
  local name="$1" chk="$2"; shift 2
  if py "$chk"; then log "$name: already done, skipped"; return 0; fi
  [ $CHECK_ONLY = 1 ] && { log "$name: would run (CPU)"; return 0; }
  run "$@"; py "$chk" || die "$name ran but its result check fails"; log "$name: done"
}
done5() { echo "import json,math,sys,os; d='$O/$1/joint/joint_g_f$2'; ok=all(os.path.exists(f) for f in (d+'/summary_val.json', d+'/saplma/summary_val.json')) and all(len(v['val_auroc']['values'])==5 and all(map(math.isfinite, v['val_auroc']['values'])) for f in (d+'/summary_val.json', d+'/saplma/summary_val.json') for v in json.load(open(f))['datasets'].values()); sys.exit(0 if ok else 1)"; }

[ $CHECK_ONLY = 1 ] && log "queue now: $(my_jobs) job(s) of $USER" || wait_queue_empty
for f in run_joint.pbs src/plus/joint.py; do [ -s "$f" ] || die "missing $f"; done
for P in $PRESETS; do
  for k in 0 1 2 3 4; do
    job "J $P fold $k: JOINT (5 seeds) + joint SAPLMA, validation only" 120 "$(done5 "$P" "$k")" run_joint.pbs 03:00:00 "LLM=$P,FOLD=$k"
  done
done
cpu "TB kill-test table docs/joint_killtest.md" "import os,sys; sys.exit(0 if os.path.exists('docs/joint_killtest.json') and os.path.exists('docs/joint_killtest.md') else 1)" \
    python scripts/joint_table.py
log "ALL DONE$([ $CHECK_ONLY = 1 ] && echo ' (--check)'): docs/joint_killtest.md"
