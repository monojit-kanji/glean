#!/bin/bash
# §25 CWSE-comparison waiter (prepared 2026-11-24 by Claude; STARTED BY THE USER). docs/beat_plan.md §25.
# Starts when the PBS queue holds none of the user's jobs. Then, for SQuAD, NQ-Open, SVAMP: dev split -> dev answers / labels /
# compact features / pooled (GPU) -> 50-row label spot-check CSV -> probes -> G (5 seeds, eval_val). Only after ALL training:
# the FINAL stage per dataset (open the seal, sealed answers / features, every method scored ONCE), then the table.
# One PBS job at a time on the fixed slice (run_cwse.pbs); STOPS AT THE FIRST ERROR; finished steps are skipped on restart;
# feature jobs are disk-gated; log logs/cwse_waiter_<start>.log; last line "ALL DONE: ..." or "STOPPED: ...".
# Every qsub -v value is ONE quoted argument (submit()).
#
#   cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
#   nohup setsid bash scripts/cwse_waiter.sh > logs/cwse_waiter.nohup 2>&1 < /dev/null &
#   bash scripts/cwse_waiter.sh --check      # step list only; submits nothing
set -u -o pipefail
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
cd "$PROJ" || exit 1
MODE=run
case "${1:-}" in --check) MODE=check ;; --argv-test) MODE=argvtest ;; esac
CHECK_ONLY=0; [ $MODE = check ] && CHECK_ONLY=1
LOGDIR="${CWSE_LOGDIR:-logs}"
QSUB="${CWSE_QSUB:-qsub}"                        # tests replace qsub by a stub that records its argv
mkdir -p "$LOGDIR"
LOG="$LOGDIR/cwse_waiter_$(date +%Y%m%d_%H%M%S).log"
O=outputs/llama2-7b-chat
C=cache/llama2-7b-chat
DATASETS="squad nq_open svamp"
declare -A NDEV=([squad]=1500 [nq_open]=1500 [svamp]=700)
declare -A NTEST=([squad]=1200 [nq_open]=1200 [svamp]=300)
PJ=run_cwse.pbs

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
exec 7> "$LOGDIR/.cwse_waiter.lock"
flock -n 7 || { echo "another cwse_waiter is running" >&2; exit 1; }
log "§25 CWSE waiter started (pid $$; mode $MODE); log $LOG"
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
  [ "${es:-x}" = 0 ] || die "$name ($id) did not exit 0 (see logs/cwse_*${id%%.*}*.out and .err)"
}
free_gb() { df -BG --output=avail "$PROJ" | tail -1 | tr -dc 0-9; }
gate() {
  local fr; fr=$(free_gb)
  if [ "$fr" -lt "$1" ]; then
    [ $CHECK_ONLY = 1 ] && { log "$2: would STOP now: ${fr} GB free < $1 GB needed"; return 1; }
    die "$2 needs $1 GB free on /Data4 (has ${fr} GB); nothing started (deletion list: docs/delete_lists/cwse_space.txt)"
  fi
  log "$2: disk ok (${fr} GB free >= $1 GB)"; return 0
}
job() {   # job <name> <poll s> <min free GB> <done check> <walltime> <-v value>
  local name="$1" poll="$2" mingb="$3" chk="$4" wt="$5" vars="$6"
  if py "$chk"; then log "$name: already done, skipped"; return 0; fi
  if [ "$mingb" -gt 0 ]; then gate "$mingb" "$name" || return 0; fi
  [ $CHECK_ONLY = 1 ] && { log "$name: would be submitted ($PJ; -v \"$vars\")"; return 0; }
  wait_queue_empty
  local id; id=$(submit "$PJ" "$wt" "$vars") || die "qsub failed for $name"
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
summ() { echo "import pathlib,sys; sys.exit(0 if all(pathlib.Path(p).exists() for p in '$*'.split()) else 1)"; }
cached() {   # cache dir, n, dataset: compact features, pooled + signals (+ SVAMP number labels)
  echo "import json,os,sys; d='$1'; i=json.load(open(d+'/index.json')) if os.path.exists(d+'/index.json') else {}; sys.exit(0 if i.get('n')==$2 and i.get('store_scope')=='answer' and os.path.exists(d+'/plus/pooled_last.npy') and os.path.exists(d+'/plus/signals.json') and ('$3'!='svamp' or os.path.exists(d+'/labels/number.json')) else 1)"; }
trained() { echo "import sys; from src.plus.cwse import training_done; sys.exit(0 if training_done('$1') else 1)"; }
gb() { echo $(( $1 * 3 / 1000 + 8 )); }       # ~2.2 MB compact + 0.5 MB pooled per answer (Llama-2), + margin

[ $CHECK_ONLY = 1 ] && log "queue now: $(my_jobs) job(s) of $USER" || wait_queue_empty
log "disk: $(free_gb) GB free (§25: ~18 GB in all; deletion list docs/delete_lists/cwse_space.txt)"
for f in "$PJ" configs/experiments/cwse.yaml src/plus/cwse.py; do [ -s "$f" ] || die "missing $f"; done
if [ $CHECK_ONLY = 1 ]; then log "0 splits --check: would run (CPU)"; else run python -m src.plus.cwse splits --check; log "0 splits re-derived = the written pools and seals (seed 0): done"; fi
[ "$(grep -c '^UNSEAL \(squad\|nq_open\|svamp\)_cwse [0-9a-f]\{16\}$' docs/beat_plan.md)" = 3 ] || die "docs/beat_plan.md §25.6 lacks its 3 UNSEAL lines"

# ---------------- dev + training (no sealed file is read here)
for ds in $DATASETS; do
  log "==================== $ds: development"
  cpu "S $ds dev split (train / val)" "$(summ ${C}__cwse/$ds/split.json)" python -m src.plus.cwse devsplit --dataset "$ds"
  job "DG $ds: ${NDEV[$ds]} answers (§20 decoding) -> labels -> COMPACT features -> pooled + signals" 120 "$(gb ${NDEV[$ds]})" \
      "$(cached "$C"__cwse/$ds ${NDEV[$ds]} $ds)" 06:00:00 "DATASET=$ds,STAGES=dev_gen"
  cpu "X $ds 50-row label spot-check docs/manual_labels/cwse_check_$ds.csv" "$(summ docs/manual_labels/cwse_check_$ds.csv)" \
      python -m src.plus.cwse export --dataset "$ds"
  job "P $ds probes (SAPLMA, linear_last, linear_mean; 5 seeds)" 60 0 "$(summ $O/$ds/cwse_probes/plus_probes/summary_val.json)" \
      02:00:00 "DATASET=$ds,STAGES=probes"
  job "T $ds G (5 seeds) + eval_val" 300 0 "$(trained $ds)" 06:00:00 "DATASET=$ds,STAGES=train"
done

# ---------------- FINAL stage: each sealed test opened once, every method scored once
for ds in $DATASETS; do
  log "==================== $ds: FINAL stage (sealed test)"
  if [ $CHECK_ONLY = 0 ]; then py "$(trained $ds)" || die "$ds training not finished: the sealed test stays closed"; fi
  job "SG $ds: open the seal -> ${NTEST[$ds]} sealed answers -> labels -> COMPACT features -> pooled" 120 "$(gb ${NTEST[$ds]})" \
      "$(cached "$C"__cwse_sealed/$ds ${NTEST[$ds]} $ds)" 06:00:00 "DATASET=$ds,STAGES=sealed_gen,FRESH_MIN_GB=$(gb ${NTEST[$ds]})"
  job "SC $ds: G, SAPLMA, linear_last, linear_mean scored ONCE" 120 0 \
      "$(summ $O/$ds/cwse_g/eval/${ds}_cwse/summary.json $O/$ds/cwse_probes/plus_probes/cwse/summary_test.json)" 03:00:00 "DATASET=$ds,STAGES=score"
done

cpu "TB table docs/cwse_comparison.md" "$(summ docs/cwse_comparison.json docs/cwse_comparison.md)" python scripts/cwse_table.py
log "ALL DONE$([ $CHECK_ONLY = 1 ] && echo ' (--check)'): docs/cwse_comparison.md"
