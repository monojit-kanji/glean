#!/bin/bash
# §25b CWSE-comparison waiter, Llama-2-13B-chat (prepared 2026-11-24 by Claude; STARTED BY THE USER). docs/beat_plan.md §25b.
# §25b.5 (amendment 5, 2026-11-25): waits (flock) on logs/.cwse13b_waiter.lock, which the §25c waiter holds while it runs, so the
# two never run at the same time. Starts when the PBS queue holds none of the user's jobs; requires the 13B weights in hf_cache.
# Then, for TriviaQA, NQ-Open, SVAMP: dev split -> dev answers / labels / compact features / pooled (GPU) -> 50-row label spot-check
# CSV -> probes -> G (5 seeds, eval_val). After their training: their FINAL stage (open the seal, sealed answers / features, every
# method scored ONCE) and the table. SQuAD LAST, the same steps, under the declared deadline 2026-11-30 23:59 IST: a SQuAD job is
# submitted only if now + its walltime ends by the deadline (the sealed step: + the scoring walltime); otherwise SQuAD is dropped
# and its seal stays closed. Then the table again (with SQuAD only if it was scored by the deadline).
# OOM (§25b.5 (3)): a job that exits non-zero with "CUDA out of memory" in its .err is resubmitted after 15 min, up to 3 retries per
# step (generation / extraction resume from the saved outputs); any other error STOPS.
# One PBS job at a time on the fixed slice (run_cwse13b.pbs); STOPS AT THE FIRST (non-OOM) ERROR; finished steps are skipped on restart;
# feature jobs are disk-gated; log logs/cwse13b_waiter_<start>.log; last line "ALL DONE: ..." or "STOPPED: ...".
# Every qsub -v value is ONE quoted argument (submit()).
#
#   cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
#   nohup setsid bash scripts/cwse13b_waiter.sh > logs/cwse13b_waiter.nohup 2>&1 < /dev/null &
#   bash scripts/cwse13b_waiter.sh --check      # step list only; submits nothing
set -u -o pipefail
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
cd "$PROJ" || exit 1
MODE=run
case "${1:-}" in --check) MODE=check ;; --argv-test) MODE=argvtest ;; --retry-test) MODE=retrytest ;; esac
CHECK_ONLY=0; [ $MODE = check ] && CHECK_ONLY=1
LOGDIR="${CWSE13B_LOGDIR:-logs}"
QSUB="${CWSE13B_QSUB:-qsub}"                        # tests replace qsub by a stub that records its argv
QSTAT="${CWSE13B_QSTAT:-qstat}"; QSELECT="${CWSE13B_QSELECT:-qselect}"     # tests: stubs
ERRDIR="${CWSE13B_ERRDIR:-logs}"                   # where run_cwse13b.pbs writes logs/cwse13b_<ds>_<jobid>.err
OOM_WAIT="${CWSE13B_OOM_WAIT:-900}"; OOM_RETRIES=3  # §25b.5 (3): 15 min, 3 retries per step
DEADLINE="${CWSE13B_DEADLINE:-$(date -d '2026-11-30 23:59:59 +0530' +%s)}"   # §25b.5 (2): 13B SQuAD deadline (IST)
mkdir -p "$LOGDIR"
LOG="$LOGDIR/cwse13b_waiter_$(date +%Y%m%d_%H%M%S).log"
O=outputs/llama2-13b-chat
C=cache/llama2-13b-chat
DATASETS="triviaqa nq_open svamp"               # §25b.5: SQuAD runs LAST, in its own section below (deadline)
declare -A NDEV=([triviaqa]=1500 [squad]=1500 [nq_open]=1500 [svamp]=700)
declare -A NTEST=([triviaqa]=500 [squad]=1200 [nq_open]=1200 [svamp]=300)
declare -A WTG=([triviaqa]=10:00:00 [squad]=16:00:00 [nq_open]=10:00:00 [svamp]=10:00:00)   # generation + extraction walltime
PJ=run_cwse13b.pbs
REPO=meta-llama/Llama-2-13b-chat-hf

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
exec 6> "$LOGDIR/.cwse13b_instance.lock"
flock -n 6 || { echo "another cwse13b_waiter is running or waiting" >&2; exit 1; }
exec 7>> "$LOGDIR/.cwse13b_waiter.lock"          # the GPU lock shared with the §25c waiter (scripts/cwse7r_waiter.sh)
log "§25b CWSE 13B waiter started (pid $$; mode $MODE); log $LOG"
if [ $MODE = check ]; then
  if flock -n 7; then log "lock $LOGDIR/.cwse13b_waiter.lock: free now"; else log "lock $LOGDIR/.cwse13b_waiter.lock: HELD (the §25c waiter is running); a real start waits here until it exits"; fi
else
  flock -n 7 || { log "waiting for the lock $LOGDIR/.cwse13b_waiter.lock (held by scripts/cwse7r_waiter.sh while it runs)"; flock 7; }
  log "lock acquired: the §25c waiter is not running"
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
is_oom() { grep -qs "CUDA out of memory" "$ERRDIR"/cwse13b_*_"${1%%.*}"*.err; }
DL_ON=0; DL_EXTRA=0; SQUAD_DROPPED=0              # §25b.5 (2): set in the SQuAD section only
hours() { local h m s; IFS=: read -r h m s <<< "$1"; echo $(( 10#$h * 3600 + 10#$m * 60 + 10#$s )); }
fits() { [ $(( $(date +%s) + $1 )) -le "$DEADLINE" ]; }   # fits <seconds>: now + seconds ends by the deadline
deadline_ok() {   # deadline_ok <name> <walltime>: 0 = may submit; 1 = SQuAD dropped (logged once)
  [ $DL_ON = 1 ] || return 0
  [ $SQUAD_DROPPED = 0 ] || return 1
  local need=$(( $(hours "$1") + DL_EXTRA * 3600 ))
  if fits $need; then log "$2: deadline ok (now + $(( need / 3600 )) h ends by $(date -d @$DEADLINE '+%F %T %Z'))"; return 0; fi
  SQUAD_DROPPED=1
  log "SQuAD DROPPED (§25b.5): $2 needs $(( need / 3600 )) h, which would end after the deadline $(date -d @$DEADLINE '+%F %T %Z'); the 13B SQuAD seal stays CLOSED; the paper reports 13B on TriviaQA, NQ-Open and SVAMP (compute cost)"
  return 1
}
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
  [ $DL_ON = 1 ] && [ $SQUAD_DROPPED = 1 ] && { log "$name: skipped (SQuAD dropped, §25b.5)"; return 0; }
  if [ "$mingb" -gt 0 ]; then gate "$mingb" "$name" || return 0; fi
  deadline_ok "$wt" "$name" || return 0
  [ $CHECK_ONLY = 1 ] && { log "$name: would be submitted ($PJ; -v \"$vars\")"; return 0; }
  local id try=0
  while :; do
    wait_queue_empty
    id=$(submit "$PJ" "$wt" "$vars") || die "qsub failed for $name"
    log "submitted $name: $id"
    wait_job "$id" "$name" "$poll" && break
    is_oom "$id" || die "$name ($id) did not exit 0 (see logs/cwse13b_*${id%%.*}*.out and .err)"
    [ $try -lt $OOM_RETRIES ] || die "$name ($id): CUDA out of memory again after $OOM_RETRIES retries (other processes on the shared slice?)"
    try=$((try + 1))
    log "$name ($id): CUDA out of memory (see its .err); retry $try/$OOM_RETRIES of the same step in $((OOM_WAIT / 60)) min (resumes from the saved outputs)"
    sleep "$OOM_WAIT"
    deadline_ok "$wt" "$name (retry $try)" || return 0
  done
  py "$chk" || die "$name finished with exit 0 but its result check fails"
  log "$name: done"
}
cpu() {
  local name="$1" chk="$2"; shift 2
  if py "$chk"; then log "$name: already done, skipped"; return 0; fi
  [ $DL_ON = 1 ] && [ $SQUAD_DROPPED = 1 ] && { log "$name: skipped (SQuAD dropped, §25b.5)"; return 0; }
  [ $CHECK_ONLY = 1 ] && { log "$name: would run (CPU)"; return 0; }
  run "$@"; py "$chk" || die "$name ran but its result check fails"; log "$name: done"
}
summ() { echo "import pathlib,sys; sys.exit(0 if all(pathlib.Path(p).exists() for p in '$*'.split()) else 1)"; }
cached() {   # cache dir, n, dataset: compact features, pooled + signals (+ SVAMP number labels)
  echo "import json,os,sys; d='$1'; i=json.load(open(d+'/index.json')) if os.path.exists(d+'/index.json') else {}; sys.exit(0 if i.get('n')==$2 and i.get('store_scope')=='answer' and os.path.exists(d+'/plus/pooled_last.npy') and os.path.exists(d+'/plus/signals.json') and ('$3'!='svamp' or os.path.exists(d+'/labels/number.json')) else 1)"; }
trained() { echo "import sys; from src.plus.cwse13b import training_done; sys.exit(0 if training_done('$1') else 1)"; }
gb() { echo $(( $1 * 5 / 1000 + 8 )); }       # 13B: ~1.56 x the 7B §25 caches (~3.4 MB compact + 0.8 MB pooled per answer), + margin
if [ $MODE = retrytest ]; then   # test hook: one step through job() with stubbed qsub / qstat / qselect (OOM retry logic)
  DL_ON="${CWSE13B_DL_ON:-0}"; DL_EXTRA="${CWSE13B_DL_EXTRA:-0}"
  job "R test step" 0 0 "$(summ "$LOGDIR/retry_done")" "${CWSE13B_WT:-00:10:00}" "DATASET=squad,STAGES=dev_gen"
  log "RETRYTEST END dropped=$SQUAD_DROPPED"; exit 0
fi
model_ok() { echo "import os,sys,json,pathlib; os.environ['HF_HUB_OFFLINE']='1'
from huggingface_hub import snapshot_download
try:
    r=pathlib.Path(snapshot_download('$REPO', local_files_only=True)); wm=json.loads((r/'model.safetensors.index.json').read_text())['weight_map']
    sys.exit(0 if all((r/f).exists() for f in set(wm.values())) and (r/'tokenizer_config.json').exists() else 1)
except Exception:
    sys.exit(1)"; }

[ $CHECK_ONLY = 1 ] && log "queue now: $(my_jobs) job(s) of $USER" || wait_queue_empty
log "disk: $(free_gb) GB free (§25b: ~60 GB of features + pooled; deletion list docs/delete_lists/cwse13b_space.txt)"
for f in "$PJ" configs/experiments/cwse13b.yaml src/plus/cwse13b.py src/plus/cwse.py; do [ -s "$f" ] || die "missing $f"; done
if py "$(model_ok)"; then log "13B weights: in hf_cache ($REPO)"
elif [ $CHECK_ONLY = 1 ]; then log "13B weights: NOT in hf_cache yet; a real start stops here (download command in the §25b report)"
else die "$REPO weights are not complete in hf_cache: download them first (safetensors only)"; fi
[ "$(grep -c '^UNSEAL \(triviaqa\|squad\|nq_open\|svamp\)_cwse13b [0-9a-f]\{16\}$' docs/beat_plan.md)" = 4 ] || die "docs/beat_plan.md §25b.3 lacks its 4 UNSEAL lines"

# ---------------- dev + training (no sealed file is read here)
dev_train() {
  local ds="$1"
  log "==================== $ds: development"
  cpu "S $ds dev split (train / val)" "$(summ ${C}__cwse13b/$ds/split.json)" python -m src.plus.cwse13b devsplit --dataset "$ds"
  job "DG $ds: ${NDEV[$ds]} answers (§20 decoding) -> labels -> COMPACT features -> pooled + signals" 120 "$(gb ${NDEV[$ds]})" \
      "$(cached "$C"__cwse13b/$ds ${NDEV[$ds]} $ds)" "${WTG[$ds]}" "DATASET=$ds,STAGES=dev_gen"
  cpu "X $ds 50-row label spot-check docs/manual_labels/cwse13b/cwse_check_$ds.csv" "$(summ docs/manual_labels/cwse13b/cwse_check_$ds.csv)" \
      python -m src.plus.cwse13b export --dataset "$ds"
  job "P $ds probes (SAPLMA, linear_last, linear_mean; 5 seeds)" 60 0 "$(summ $O/$ds/cwse_probes/plus_probes/summary_val.json)" \
      02:00:00 "DATASET=$ds,STAGES=probes"
  job "T $ds G (5 seeds) + eval_val" 300 0 "$(trained $ds)" 08:00:00 "DATASET=$ds,STAGES=train"
}
for ds in $DATASETS; do dev_train "$ds"; done

# ---------------- FINAL stage: each sealed test opened once, every method scored once
# first: the 13B seal files = their sources (ids + sha256). Done only here: no seal or test file is read before the final stage
# (the §25 splits are not re-derived by this waiter either: that reads the test parquets)
if [ $CHECK_ONLY = 1 ]; then log "F0 seals --check: would run (CPU)"
else run python -m src.plus.cwse13b seals --check; log "F0 13B seals = their sources (same ids / sha256): done"; fi
final_stage() {
  local ds="$1"
  log "==================== $ds: FINAL stage (sealed test)"
  if [ $DL_ON = 1 ] && [ $SQUAD_DROPPED = 1 ]; then log "$ds FINAL stage: skipped (SQuAD dropped, §25b.5); the seal stays closed"; return 0; fi
  if [ $CHECK_ONLY = 0 ]; then py "$(trained $ds)" || die "$ds training not finished: the sealed test stays closed"; fi
  DL_EXTRA=4                                      # the sealed step must leave time for the scoring job (walltime 4 h)
  job "SG $ds: open the seal -> ${NTEST[$ds]} sealed answers -> labels -> COMPACT features -> pooled" 120 "$(gb ${NTEST[$ds]})" \
      "$(cached "$C"__cwse13b_sealed/$ds ${NTEST[$ds]} $ds)" "${WTG[$ds]}" "DATASET=$ds,STAGES=sealed_gen,FRESH_MIN_GB=$(gb ${NTEST[$ds]})"
  DL_EXTRA=0
  job "SC $ds: G, SAPLMA, linear_last, linear_mean scored ONCE" 120 0 \
      "$(scored $ds)" 04:00:00 "DATASET=$ds,STAGES=score"
}
scored() { summ $O/$1/cwse_g/eval/${1}_cwse13b/summary.json $O/$1/cwse_probes/plus_probes/cwse13b/summary_test.json; }
in_time() {   # SQuAD counts only if both score files were written by the deadline (§25b.5)
  echo "import os,sys; f=['$O/squad/cwse_g/eval/squad_cwse13b/summary.json','$O/squad/cwse_probes/plus_probes/cwse13b/summary_test.json']; sys.exit(0 if all(os.path.exists(x) and os.path.getmtime(x) <= $DEADLINE for x in f) else 1)"; }
tabled() { echo "import json,sys; sys.exit(0 if json.load(open('docs/cwse13b_comparison.json')).get('datasets') == '$*'.split() else 1)"; }
for ds in $DATASETS; do final_stage "$ds"; done
cpu "TB table docs/cwse13b_comparison.md (TriviaQA, NQ-Open, SVAMP)" "$(tabled triviaqa nq_open svamp)" python scripts/cwse13b_table.py --datasets triviaqa nq_open svamp

# ---------------- SQuAD LAST (§25b.5): dev + training, then its FINAL stage, under the declared deadline
log "==================== squad (LAST; deadline $(date -d @$DEADLINE '+%F %T %Z'))"
DL_ON=1
if ! py "$(scored squad)"; then
  dev_train squad
  final_stage squad
fi
if py "$(scored squad)" && py "$(in_time)"; then
  cpu "TB table docs/cwse13b_comparison.md (all 4 datasets)" "$(tabled triviaqa squad nq_open svamp)" python scripts/cwse13b_table.py --datasets triviaqa squad nq_open svamp
  log "ALL DONE$([ $CHECK_ONLY = 1 ] && echo ' (--check)'): docs/cwse13b_comparison.md (4 datasets)"
elif py "$(scored squad)"; then
  log "SQuAD was scored AFTER the deadline (§25b.5): not reported; the table stays TriviaQA, NQ-Open, SVAMP"
  log "ALL DONE$([ $CHECK_ONLY = 1 ] && echo ' (--check)'): docs/cwse13b_comparison.md (TriviaQA, NQ-Open, SVAMP; SQuAD after the deadline)"
elif [ $CHECK_ONLY = 1 ]; then
  log "ALL DONE (--check): docs/cwse13b_comparison.md (SQuAD $([ $SQUAD_DROPPED = 1 ] && echo 'would be DROPPED' || echo 'would run'))"
else
  [ $SQUAD_DROPPED = 1 ] || die "SQuAD neither scored nor dropped (unexpected)"
  log "ALL DONE: docs/cwse13b_comparison.md (TriviaQA, NQ-Open, SVAMP; SQuAD dropped for compute cost, §25b.5; its seal stays closed)"
fi
