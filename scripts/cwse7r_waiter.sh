#!/bin/bash
# §25c corrected 7B re-run waiter (prepared 2026-11-24 by Claude; STARTED BY THE USER). docs/beat_plan.md §25c.
# §25c.3 (amendment 5, 2026-11-25): §25c runs NEXT, independently of §25b (no 13B ALL DONE required). It takes (flock, blocking)
# logs/.cwse13b_waiter.lock and HOLDS it for its whole run; the 13B waiter waits for that lock, so the two never run at the same time.
# OOM: a job that exits non-zero with "CUDA out of memory" in its .err is resubmitted after 15 min, up to 3 retries per step
# (generation / extraction resume from the saved outputs); any other error STOPS.
# Starts when the PBS queue holds none of the user's jobs; requires the 7B weights in hf_cache. Then, for SQuAD, NQ-Open, SVAMP: dev split -> dev answers / labels /
# compact features / pooled (GPU) -> 50-row label spot-check CSV -> probes -> G (5 seeds, eval_val). Only after ALL training:
# the FINAL stage per dataset (open the seal, sealed answers / features, every method scored ONCE), then the table.
# One PBS job at a time on the fixed slice (run_cwse7r.pbs); STOPS AT THE FIRST ERROR; finished steps are skipped on restart;
# feature jobs are disk-gated; log logs/cwse7r_waiter_<start>.log; last line "ALL DONE: ..." or "STOPPED: ...".
# Every qsub -v value is ONE quoted argument (submit()).
#
#   cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
#   nohup setsid bash scripts/cwse7r_waiter.sh > logs/cwse7r_waiter.nohup 2>&1 < /dev/null &
#   bash scripts/cwse7r_waiter.sh --check      # step list only; submits nothing
set -u -o pipefail
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
cd "$PROJ" || exit 1
MODE=run
case "${1:-}" in --check) MODE=check ;; --argv-test) MODE=argvtest ;; --lock-test) MODE=locktest ;; --retry-test) MODE=retrytest ;; esac
CHECK_ONLY=0; [ $MODE = check ] && CHECK_ONLY=1
LOGDIR="${CWSE7R_LOGDIR:-logs}"
LOCK13="${CWSE7R_LOCK13:-$LOGDIR/.cwse13b_waiter.lock}"
QSUB="${CWSE7R_QSUB:-qsub}"                        # tests replace qsub by a stub that records its argv
QSTAT="${CWSE7R_QSTAT:-qstat}"; QSELECT="${CWSE7R_QSELECT:-qselect}"     # tests: stubs
ERRDIR="${CWSE7R_ERRDIR:-logs}"                    # where run_cwse7r.pbs writes logs/cwse7r_<ds>_<jobid>.err
OOM_WAIT="${CWSE7R_OOM_WAIT:-900}"; OOM_RETRIES=3   # §25c.3: 15 min, 3 retries per step
mkdir -p "$LOGDIR"
LOG="$LOGDIR/cwse7r_waiter_$(date +%Y%m%d_%H%M%S).log"
O=outputs/llama2-7b-chat
C=cache/llama2-7b-chat
DATASETS="squad nq_open svamp"
declare -A NDEV=([squad]=1500 [nq_open]=1500 [svamp]=700)
declare -A NTEST=([squad]=1200 [nq_open]=1200 [svamp]=300)
PJ=run_cwse7r.pbs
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
  submit "$PJ" 00:10:00 "DATASET=squad,STAGES=sealed_gen score,FOLDS=0 1 2 3 4,FRESH_MIN_GB=12"
  exit $?
fi
exec 7> "$LOGDIR/.cwse7r_waiter.lock"
flock -n 7 || { echo "another cwse7r_waiter is running" >&2; exit 1; }
exec 8>> "$LOCK13"                              # append mode: the 13B waiter's lock file is not truncated
log "§25c CWSE 7B corrected re-run waiter started (pid $$; mode $MODE); log $LOG"
if [ $MODE = check ]; then
  if flock -n 8; then log "lock $LOCK13: free now"; flock -u 8; else log "lock $LOCK13: HELD (cwse13b_waiter.sh running); a real start waits here until it exits"; fi
else
  flock -n 8 || { log "waiting for the lock $LOCK13 (held by scripts/cwse13b_waiter.sh while it runs)"; flock 8; }   # BLOCKING
  log "lock acquired and HELD for this whole run: the 13B waiter cannot run at the same time (§25c.3: no 13B ALL DONE required)"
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
is_oom() { grep -qs "CUDA out of memory" "$ERRDIR"/cwse7r_*_"${1%%.*}"*.err; }
free_gb() { df -BG --output=avail "$PROJ" | tail -1 | tr -dc 0-9; }
gate() {
  local fr; fr=$(free_gb)
  if [ "$fr" -lt "$1" ]; then
    [ $CHECK_ONLY = 1 ] && { log "$2: would STOP now: ${fr} GB free < $1 GB needed"; return 1; }
    die "$2 needs $1 GB free on /Data4 (has ${fr} GB); nothing started (deletion list: docs/delete_lists/cwse13b_space.txt)"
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
    is_oom "$id" || die "$name ($id) did not exit 0 (see logs/cwse7r_*${id%%.*}*.out and .err)"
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
cached() {   # cache dir, n, dataset: compact features, pooled + signals (+ SVAMP number labels)
  echo "import json,os,sys; d='$1'; i=json.load(open(d+'/index.json')) if os.path.exists(d+'/index.json') else {}; sys.exit(0 if i.get('n')==$2 and i.get('store_scope')=='answer' and os.path.exists(d+'/plus/pooled_last.npy') and os.path.exists(d+'/plus/signals.json') and ('$3'!='svamp' or os.path.exists(d+'/labels/number.json')) else 1)"; }
trained() { echo "import sys; from src.plus.cwse7r import training_done; sys.exit(0 if training_done('$1') else 1)"; }
gb() { echo $(( $1 * 3 / 1000 + 8 )); }       # 7B: ~2.2 MB compact + 0.5 MB pooled per answer (§25), + margin
if [ $MODE = retrytest ]; then   # test hook: one step through job() with stubbed qsub / qstat / qselect (OOM retry logic)
  job "R test step" 0 0 "$(summ "$LOGDIR/retry_done")" 00:10:00 "DATASET=squad,STAGES=dev_gen"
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
log "disk: $(free_gb) GB free (§25c: ~25 GB of features + pooled, as §25)"
for f in "$PJ" configs/experiments/cwse7r.yaml src/plus/cwse7r.py src/plus/cwse13b.py src/plus/cwse.py; do [ -s "$f" ] || die "missing $f"; done
if py "$(model_ok)"; then log "7B weights: in hf_cache ($REPO)"
elif [ $CHECK_ONLY = 1 ]; then log "7B weights: NOT in hf_cache; a real start stops here"
else die "$REPO weights are not complete in hf_cache: download them first (safetensors only)"; fi
[ "$(grep -c '^UNSEAL \(squad\|nq_open\|svamp\)_cwse7r [0-9a-f]\{16\}$' docs/beat_plan.md)" = 3 ] || die "docs/beat_plan.md §25c.2 lacks its 3 UNSEAL lines"

# ---------------- dev + training (no sealed file is read here)
for ds in $DATASETS; do
  log "==================== $ds: development"
  cpu "S $ds dev split (train / val)" "$(summ ${C}__cwse7r/$ds/split.json)" python -m src.plus.cwse7r devsplit --dataset "$ds"
  job "DG $ds: ${NDEV[$ds]} answers (§20 decoding) -> labels -> COMPACT features -> pooled + signals" 120 "$(gb ${NDEV[$ds]})" \
      "$(cached "$C"__cwse7r/$ds ${NDEV[$ds]} $ds)" 08:00:00 "DATASET=$ds,STAGES=dev_gen"
  cpu "X $ds 50-row label spot-check docs/manual_labels/cwse7r/cwse_check_$ds.csv" "$(summ docs/manual_labels/cwse7r/cwse_check_$ds.csv)" \
      python -m src.plus.cwse7r export --dataset "$ds"
  job "P $ds probes (SAPLMA, linear_last, linear_mean; 5 seeds)" 60 0 "$(summ $O/$ds/cwse7r_probes/plus_probes/summary_val.json)" \
      02:00:00 "DATASET=$ds,STAGES=probes"
  job "T $ds G (5 seeds) + eval_val" 300 0 "$(trained $ds)" 08:00:00 "DATASET=$ds,STAGES=train"
done

# ---------------- FINAL stage: each sealed test opened once, every method scored once
# first: the §25c seal files = their sources (ids + sha256). Done only here: no seal or test file is read before the final stage
# (the §25 splits are not re-derived by this waiter either: that reads the test parquets)
if [ $CHECK_ONLY = 1 ]; then log "F0 seals --check: would run (CPU)"
else run python -m src.plus.cwse7r seals --check; log "F0 §25c seals = their sources (same ids / sha256): done"; fi
for ds in $DATASETS; do
  log "==================== $ds: FINAL stage (sealed test)"
  if [ $CHECK_ONLY = 0 ]; then py "$(trained $ds)" || die "$ds training not finished: the sealed test stays closed"; fi
  job "SG $ds: open the seal -> ${NTEST[$ds]} sealed answers -> labels -> COMPACT features -> pooled" 120 "$(gb ${NTEST[$ds]})" \
      "$(cached "$C"__cwse7r_sealed/$ds ${NTEST[$ds]} $ds)" 08:00:00 "DATASET=$ds,STAGES=sealed_gen,FRESH_MIN_GB=$(gb ${NTEST[$ds]})"
  job "SC $ds: G, SAPLMA, linear_last, linear_mean scored ONCE" 120 0 \
      "$(summ $O/$ds/cwse7r_g/eval/${ds}_cwse7r/summary.json $O/$ds/cwse7r_probes/plus_probes/cwse7r/summary_test.json)" 04:00:00 "DATASET=$ds,STAGES=score"
done

cpu "TB table docs/cwse7r_comparison.md" "$(summ docs/cwse7r_comparison.json docs/cwse7r_comparison.md)" python scripts/cwse7r_table.py
log "ALL DONE$([ $CHECK_ONLY = 1 ] && echo ' (--check)'): docs/cwse7r_comparison.md"
