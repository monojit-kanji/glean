#!/bin/bash
# §26 NQ-Open 5k-train arm waiter, llama2-7b-chat (prepared 2026-11-25 by Claude; STARTED BY THE USER). docs/beat_plan.md §26.
# Takes (flock, blocking) logs/.cwse13b_waiter.lock, the lock the §25b 13B waiter holds while it runs, and HOLDS it for its whole
# run: §26 starts when the 13B waiter ends, and the two never run at the same time. Starts when the PBS queue holds none of the
# user's jobs; requires the 7B weights in hf_cache. Then: the add split -> the 3,800 new answers / compact features / pooled (GPU)
# -> 50-row label spot-check CSV -> the 5k view (CPU) -> probes -> G (5 seeds, eval_val). Only after that training: the FINAL
# stage (open the nq_open_fresh26 seal once, sealed answers / features; the 5k AND the §25c 1.2k models each scored ONCE), then
# the table. One PBS job at a time on the fixed slice (run_nq26.pbs); feature steps are disk-gated; finished steps are skipped
# on restart. OOM (as §25b.5 (3)): a job that exits non-zero with "CUDA out of memory" in its .err is resubmitted after 15 min, up
# to 3 retries per step; any other error STOPS. Log logs/nq26_waiter_<start>.log; last line "ALL DONE: ..." or "STOPPED: ...".
# Every qsub -v value is ONE quoted argument (submit()).
#
#   cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
#   nohup setsid bash scripts/nq26_waiter.sh > logs/nq26_waiter.nohup 2>&1 < /dev/null &
#   bash scripts/nq26_waiter.sh --check      # step list only; submits nothing
set -u -o pipefail
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
cd "$PROJ" || exit 1
MODE=run
case "${1:-}" in --check) MODE=check ;; --argv-test) MODE=argvtest ;; --lock-test) MODE=locktest ;; --retry-test) MODE=retrytest ;; esac
CHECK_ONLY=0; [ $MODE = check ] && CHECK_ONLY=1
LOGDIR="${NQ26_LOGDIR:-logs}"
LOCK13="${NQ26_LOCK13:-$LOGDIR/.cwse13b_waiter.lock}"
QSUB="${NQ26_QSUB:-qsub}"                          # tests replace qsub by a stub that records its argv
QSTAT="${NQ26_QSTAT:-qstat}"; QSELECT="${NQ26_QSELECT:-qselect}"     # tests: stubs
ERRDIR="${NQ26_ERRDIR:-logs}"                      # where run_nq26.pbs writes logs/nq26_nq_open_<jobid>.err
OOM_WAIT="${NQ26_OOM_WAIT:-900}"; OOM_RETRIES=3     # as §25b.5 (3): 15 min, 3 retries per step
mkdir -p "$LOGDIR"
LOG="$LOGDIR/nq26_waiter_$(date +%Y%m%d_%H%M%S).log"
O=outputs/llama2-7b-chat/nq_open
C=cache/llama2-7b-chat
PJ=run_nq26.pbs
REPO=meta-llama/Llama-2-7b-chat-hf

log() { echo "$(date '+%F %T') $*" | tee -a "$LOG" >&2; }
die() { log "STOPPED: $*"; log "nothing after this step was run; fix the cause and start the waiter again (finished steps are skipped)"; exit 1; }
run() { log "RUN: $*"; "$@" >> "$LOG" 2>&1; local rc=$?; [ $rc -eq 0 ] || die "exit $rc from: $*"; }
py() { python -c "$1" >> "$LOG" 2>&1; }
submit() {   # submit <pbs script> <walltime> <-v value>: the -v value is ONE argument (it may hold spaces)
  local pbs="$1" wt="$2" vars="$3"
  "$QSUB" -l "walltime=$wt" -v "$vars" "$pbs"
}
if [ $MODE = argvtest ]; then   # test hook: one submission through submit() with values holding spaces (QSUB is a stub)
  submit "$PJ" 00:10:00 "STAGES=sealed_gen score,FOLDS=0 1 2 3 4,FRESH_MIN_GB=12"
  exit $?
fi
exec 7> "$LOGDIR/.nq26_waiter.lock"
flock -n 7 || { echo "another nq26_waiter is running" >&2; exit 1; }
exec 8>> "$LOCK13"                              # append mode: the shared lock file is not truncated
log "§26 NQ-Open 5k waiter started (pid $$; mode $MODE); log $LOG"
if [ $MODE = check ]; then
  if flock -n 8; then log "lock $LOCK13: free now"; flock -u 8; else log "lock $LOCK13: HELD (the 13B waiter is running); a real start waits here until it exits"; fi
else
  flock -n 8 || { log "waiting for the lock $LOCK13 (held by scripts/cwse13b_waiter.sh while it runs)"; flock 8; }   # BLOCKING
  log "lock acquired and HELD for this whole run: the 13B waiter has ended and cannot run at the same time"
  [ $MODE = locktest ] && { log "--lock-test: done"; exit 0; }
fi
source /apps/compilers/anaconda3/etc/profile.d/conda.sh && conda activate tracklgd || die "conda activate tracklgd failed"
export HF_HOME="$PROJ/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONPATH="$PROJ"

qattr() { "$QSTAT" -x -f "$1" 2>/dev/null | awk -F' = ' -v k="$2" '$1 ~ "^ *"k"$" {print $2}'; }
my_jobs() { "$QSELECT" -u "$USER" -s QRHE 2>/dev/null | wc -l; }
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
  [ "${es:-x}" = 0 ]                              # the caller decides: OOM retry or STOP
}
is_oom() { grep -qs "CUDA out of memory" "$ERRDIR"/nq26_*_"${1%%.*}"*.err; }
free_gb() { df -BG --output=avail "$PROJ" | tail -1 | tr -dc 0-9; }
gate() {
  local fr; fr=$(free_gb)
  if [ "$fr" -lt "$1" ]; then
    [ $CHECK_ONLY = 1 ] && { log "$2: would STOP now: ${fr} GB free < $1 GB needed"; return 1; }
    die "$2 needs $1 GB free on /Data4 (has ${fr} GB); nothing started (deletion list: docs/delete_lists/nq26_space.txt)"
  fi
  log "$2: disk ok (${fr} GB free >= $1 GB)"; return 0
}
job() {   # job <name> <poll s> <min free GB> <done check> <walltime> <-v value>
  local name="$1" poll="$2" mingb="$3" chk="$4" wt="$5" vars="$6"
  if py "$chk"; then log "$name: already done, skipped"; return 0; fi
  if [ "$mingb" -gt 0 ]; then gate "$mingb" "$name" || return 0; fi
  [ $CHECK_ONLY = 1 ] && { log "$name: would be submitted ($PJ; -v \"$vars\")"; return 0; }
  local id try=0
  while :; do
    wait_queue_empty
    id=$(submit "$PJ" "$wt" "$vars") || die "qsub failed for $name"
    log "submitted $name: $id"
    wait_job "$id" "$name" "$poll" && break
    is_oom "$id" || die "$name ($id) did not exit 0 (see logs/nq26_*${id%%.*}*.out and .err)"
    [ $try -lt $OOM_RETRIES ] || die "$name ($id): CUDA out of memory again after $OOM_RETRIES retries (other processes on the shared slice?)"
    try=$((try + 1))
    log "$name ($id): CUDA out of memory (see its .err); retry $try/$OOM_RETRIES of the same step in $((OOM_WAIT / 60)) min (resumes from the saved outputs)"
    sleep "$OOM_WAIT"
  done
  py "$chk" || die "$name finished with exit 0 but its result check fails"
  log "$name: done"
}
cpu() {
  local name="$1" chk="$2"; shift 2
  if py "$chk"; then log "$name: already done, skipped"; return 0; fi
  [ $CHECK_ONLY = 1 ] && { log "$name: would run (CPU)"; return 0; }
  run "$@"; py "$chk" || die "$name ran but its result check fails"; log "$name: done"
}
summ() { echo "import pathlib,sys; sys.exit(0 if all(pathlib.Path(p).exists() for p in '$*'.split()) else 1)"; }
cached() {   # cache dir, n: compact features, pooled + signals
  echo "import json,os,sys; d='$1'; i=json.load(open(d+'/index.json')) if os.path.exists(d+'/index.json') else {}; sys.exit(0 if i.get('n')==$2 and i.get('store_scope')=='answer' and os.path.exists(d+'/plus/pooled_last.npy') and os.path.exists(d+'/plus/signals.json') else 1)"; }
trained() { echo "import sys; from src.plus.nq26 import training_done; sys.exit(0 if training_done() else 1)"; }
viewed() { echo "import sys; from src.plus.nq26 import view_complete; sys.exit(0 if view_complete() else 1)"; }
if [ $MODE = retrytest ]; then   # test hook: one step through job() with stubbed qsub / qstat / qselect (OOM retry logic)
  job "R test step" 0 0 "$(summ "$LOGDIR/retry_done")" 00:10:00 "STAGES=add_gen"
  log "RETRYTEST END"; exit 0
fi
model_ok() { echo "import os,sys,json,pathlib; os.environ['HF_HUB_OFFLINE']='1'
from huggingface_hub import snapshot_download
try:
    r=pathlib.Path(snapshot_download('$REPO', local_files_only=True)); wm=json.loads((r/'model.safetensors.index.json').read_text())['weight_map']
    sys.exit(0 if all((r/f).exists() for f in set(wm.values())) and (r/'tokenizer_config.json').exists() else 1)
except Exception:
    sys.exit(1)"; }

[ $CHECK_ONLY = 1 ] && log "queue now: $(my_jobs) job(s) of $USER" || wait_queue_empty
log "disk: $(free_gb) GB free (§26: ~14 GB new answers + ~3 GB view + ~5 GB fresh test)"
for f in "$PJ" configs/experiments/nq26.yaml configs/experiments/cwse7r.yaml src/plus/nq26.py src/plus/cwse7r.py src/plus/cwse.py \
         data/plus/nq_open_nq26_ids.json; do [ -s "$f" ] || die "missing $f"; done
if py "$(model_ok)"; then log "7B weights: in hf_cache ($REPO)"
elif [ $CHECK_ONLY = 1 ]; then log "7B weights: NOT in hf_cache; a real start stops here"
else die "$REPO weights are not complete in hf_cache: download them first (safetensors only)"; fi
[ "$(grep -c '^UNSEAL nq_open_fresh26 [0-9a-f]\{16\}$' docs/beat_plan.md)" = 1 ] || die "docs/beat_plan.md §26.7 lacks its UNSEAL line"
py "$(cached "$C"__cwse7r/nq_open 1500)" || die "the §25c NQ-Open cache (1,500 answers) is missing: §26 reuses it"
py "import sys; from src.plus.cwse7r import training_done; sys.exit(0 if training_done('nq_open') else 1)" || die "the §25c NQ-Open 1.2k models are missing"

# ---------------- dev + training (no sealed or test file is read here)
log "==================== nq_open 5k: development"
cpu "S add split (the 3,800 new train ids)" "$(summ ${C}__nq26add/nq_open/split.json)" python -m src.plus.nq26 addsplit
job "DG 3,800 new answers (§25c protocol) -> labels -> COMPACT features -> pooled + signals" 120 18 \
    "$(cached "$C"__nq26add/nq_open 3800)" 06:00:00 "STAGES=add_gen"
cpu "X 50-row label spot-check docs/manual_labels/nq26/cwse_check_nq_open.csv" "$(summ docs/manual_labels/nq26/cwse_check_nq_open.csv)" \
    python -m src.plus.nq26 export
if ! py "$(viewed)"; then gate 4 "V the 5k view" || true; fi
cpu "V the 5k view (train 1,200 + 3,800; val 300; symlinks + copied rows)" "$(viewed)" python -m src.plus.nq26 view
job "P probes on the 5k view (SAPLMA, linear_last, linear_mean; 5 seeds)" 60 0 "$(summ $O/nq26_probes/plus_probes/summary_val.json)" \
    02:00:00 "STAGES=probes"
job "T G on the 5k view (5 seeds) + eval_val" 300 0 "$(trained)" 06:00:00 "STAGES=train"

# ---------------- FINAL stage: the fresh test opened once; the 5k and the 1.2k models each scored once
# first: the seal file = its sha256 and disjoint from the pool (ids only). Done only here: no seal or test file is read before.
if [ $CHECK_ONLY = 1 ]; then log "F0 sealcheck: would run (CPU)"
else run python -m src.plus.nq26 sealcheck; log "F0 the nq_open_fresh26 seal: sha256 ok, disjoint from the pool: done"; fi
log "==================== nq_open: FINAL stage (fresh sealed test)"
if [ $CHECK_ONLY = 0 ]; then py "$(trained)" || die "5k training not finished: the fresh test stays closed"; fi
job "SG open the seal -> 1200 fresh sealed answers -> labels -> COMPACT features -> pooled" 120 7 \
    "$(cached "$C"__nq26_sealed/nq_open 1200)" 06:00:00 "STAGES=sealed_gen,FRESH_MIN_GB=7"
job "SC 5k G + probes and 1.2k G + probes scored ONCE on the fresh test" 120 0 \
    "$(summ $O/nq26_g/eval/nq_open_nq26/summary.json $O/nq26_probes/plus_probes/nq26/summary_test.json $O/cwse7r_g/eval/nq_open_nq26/summary.json $O/cwse7r_probes/plus_probes/nq26/summary_test.json)" \
    03:00:00 "STAGES=score"

cpu "TB table docs/nq26_comparison.md" "$(summ docs/nq26_comparison.json docs/nq26_comparison.md)" python scripts/nq26_table.py
log "ALL DONE$([ $CHECK_ONLY = 1 ] && echo ' (--check)'): docs/nq26_comparison.md"
