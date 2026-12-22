#!/bin/bash
# §28 Part A waiter: Llama-2-13B SQuAD, sealed (prepared 2026-11-29 by Claude; STARTED BY THE USER). docs/beat_plan.md §28.A.
# Takes the shared GPU lock logs/.cwse13b_waiter.lock (blocking) and holds it while it runs, so no other 13B / §28 waiter runs at the
# same time (§28.B training waits for it). Starts when the PBS queue holds none of the user's jobs; requires the 13B weights.
# Steps (the UNCHANGED §25b code through run_cwse13b_squad.pbs): dev split (exists) -> dev answers (resumes the 520 cached) / labels /
# COMPACT features / pooled (GPU) -> 50-row label spot-check CSV -> probes -> G (5 seeds, eval_val). FINAL stage, only after training and
# only if the CWSE value is confirmed in §28 (line CWSE13B_SQUAD_CONFIRMED): seal check -> open the seal squad_cwse13b (once) -> 1,200
# sealed answers / features -> every method scored ONCE -> docs/cwse13b_squad_comparison.md.
# DEADLINE (§28.A): a job is submitted only if now + its walltime ends by 2026-12-02 23:59:59 IST (the sealed step: + the scoring walltime);
# otherwise Part A is DROPPED (the seal stays closed) and the table says "not run (compute)".
# OOM: a job that exits non-zero with "CUDA out of memory" in its .err is resubmitted after 15 min, up to 3 retries (resume from saved
# outputs); any other error STOPS. Feature jobs are disk-gated (dev 10 GB, sealed 8 GB; §28.0). One PBS job at a time.
# Log logs/cwse13b_squad_waiter_<start>.log; last line "ALL DONE: ..." or "STOPPED: ...".
#
#   cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
#   nohup setsid bash scripts/cwse13b_squad_waiter.sh > logs/cwse13b_squad_waiter.nohup 2>&1 < /dev/null &
#   bash scripts/cwse13b_squad_waiter.sh --check      # step list only; submits nothing
set -u -o pipefail
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
cd "$PROJ" || exit 1
MODE=run
case "${1:-}" in --check) MODE=check ;; --argv-test) MODE=argvtest ;; --retry-test) MODE=retrytest ;; esac
CHECK_ONLY=0; [ $MODE = check ] && CHECK_ONLY=1
P_=CWSE13B_SQUAD
LOGDIR="${CWSE13B_SQUAD_LOGDIR:-logs}"
QSUB="${CWSE13B_SQUAD_QSUB:-qsub}"
QSTAT="${CWSE13B_SQUAD_QSTAT:-qstat}"; QSELECT="${CWSE13B_SQUAD_QSELECT:-qselect}"
ERRDIR="${CWSE13B_SQUAD_ERRDIR:-logs}"                  # run_cwse13b.pbs writes logs/cwse13b_squad_<jobid>.err
OOM_WAIT="${CWSE13B_SQUAD_OOM_WAIT:-900}"; OOM_RETRIES=3
DEADLINE="${CWSE13B_SQUAD_DEADLINE:-$(date -d '2026-12-02 23:59:59 +0530' +%s)}"
PLAN="${CWSE13B_SQUAD_PLAN:-docs/beat_plan.md}"
mkdir -p "$LOGDIR"
LOG="$LOGDIR/cwse13b_squad_waiter_$(date +%Y%m%d_%H%M%S).log"
O=outputs/llama2-13b-chat/squad
C=cache/llama2-13b-chat
PJ=run_cwse13b_squad.pbs
REPO=meta-llama/Llama-2-13b-chat-hf
WT_DG=16:00:00; WT_SG=32:00:00; WT_SC=04:00:00   # §28.12a: WT_SG 12 h -> 32 h

log() { echo "$(date '+%F %T') $*" | tee -a "$LOG" >&2; }
die() { log "STOPPED: $*"; log "nothing after this step was run; fix the cause and start the waiter again (finished steps are skipped)"; exit 1; }
run() { log "RUN: $*"; "$@" >> "$LOG" 2>&1; local rc=$?; [ $rc -eq 0 ] || die "exit $rc from: $*"; }
py() { python -c "$1" >> "$LOG" 2>&1; }
submit() {   # submit <pbs script> <walltime> <-v value>: the -v value is ONE argument
  local pbs="$1" wt="$2" vars="$3"
  "$QSUB" -l "walltime=$wt" -v "$vars" "$pbs"
}
if [ $MODE = argvtest ]; then
  submit "$PJ" 00:10:00 "STAGES=sealed_gen score,FRESH_MIN_GB=8"
  exit $?
fi
exec 6> "$LOGDIR/.cwse13b_squad_instance.lock"
flock -n 6 || { echo "another cwse13b_squad_waiter is running or waiting" >&2; exit 1; }
exec 7>> "$LOGDIR/.cwse13b_waiter.lock"          # the shared 13B GPU lock (§25b / §28.B waiters)
log "§28 Part A waiter (13B SQuAD) started (pid $$; mode $MODE); log $LOG; deadline $(date -d @$DEADLINE '+%F %T %Z')"
if [ $MODE = check ]; then
  if flock -n 7; then log "lock $LOGDIR/.cwse13b_waiter.lock: free now"; else log "lock $LOGDIR/.cwse13b_waiter.lock: HELD; a real start waits here"; fi
else
  flock -n 7 || { log "waiting for the lock $LOGDIR/.cwse13b_waiter.lock"; flock 7; }
  log "lock acquired"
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
  [ "${es:-x}" = 0 ]
}
is_oom() { grep -qs "CUDA out of memory" "$ERRDIR"/cwse13b_*_"${1%%.*}"*.err; }
DL_EXTRA=0; DROPPED=0
hours() { local h m s; IFS=: read -r h m s <<< "$1"; echo $(( 10#$h * 3600 + 10#$m * 60 + 10#$s )); }
deadline_ok() {   # deadline_ok <walltime> <name>: 0 = may submit; 1 = Part A dropped (logged once)
  [ $DROPPED = 0 ] || return 1
  local need=$(( $(hours "$1") + DL_EXTRA * 3600 ))
  if [ $(( $(date +%s) + need )) -le "$DEADLINE" ]; then log "$2: deadline ok (now + $(( need / 3600 )) h ends by $(date -d @$DEADLINE '+%F %T %Z'))"; return 0; fi
  DROPPED=1
  log "PART A DROPPED (§28.A): $2 needs $(( need / 3600 )) h, which would end after the deadline $(date -d @$DEADLINE '+%F %T %Z'); the 13B SQuAD seal stays CLOSED; reported as 'not run (compute)'"
  return 1
}
free_gb() { df -BG --output=avail "$PROJ" | tail -1 | tr -dc 0-9; }
gate() {
  local fr; fr=$(free_gb)
  if [ "$fr" -lt "$1" ]; then
    [ $CHECK_ONLY = 1 ] && { log "$2: would STOP now: ${fr} GB free < $1 GB needed"; return 1; }
    die "$2 needs $1 GB free on /Data4 (has ${fr} GB); nothing started (candidates: docs/delete_lists/cwse13b_squad_space.txt)"
  fi
  log "$2: disk ok (${fr} GB free >= $1 GB)"; return 0
}
job() {   # job <name> <poll s> <min free GB> <done check> <walltime> <-v value>
  local name="$1" poll="$2" mingb="$3" chk="$4" wt="$5" vars="$6"
  if py "$chk"; then log "$name: already done, skipped"; return 0; fi
  [ $DROPPED = 1 ] && { log "$name: skipped (Part A dropped)"; return 0; }
  if [ "$mingb" -gt 0 ]; then gate "$mingb" "$name" || return 0; fi
  deadline_ok "$wt" "$name" || return 0
  [ $CHECK_ONLY = 1 ] && { log "$name: would be submitted ($PJ; -v \"$vars\")"; return 0; }
  local id try=0
  while :; do
    wait_queue_empty
    id=$(submit "$PJ" "$wt" "$vars") || die "qsub failed for $name"
    log "submitted $name: $id"
    wait_job "$id" "$name" "$poll" && break
    is_oom "$id" || die "$name ($id) did not exit 0 (see logs/cwse13b_squad_${id%%.*}*.out and .err)"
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
  [ $DROPPED = 1 ] && { log "$name: skipped (Part A dropped)"; return 0; }
  [ $CHECK_ONLY = 1 ] && { log "$name: would run (CPU)"; return 0; }
  run "$@"; py "$chk" || die "$name ran but its result check fails"; log "$name: done"
}
summ() { echo "import pathlib,sys; sys.exit(0 if all(pathlib.Path(p).exists() for p in '$*'.split()) else 1)"; }
cached() {   # cache dir, n: compact features, pooled + signals
  echo "import json,os,sys; d='$1'; i=json.load(open(d+'/index.json')) if os.path.exists(d+'/index.json') else {}; sys.exit(0 if i.get('n')==$2 and i.get('store_scope')=='answer' and os.path.exists(d+'/plus/pooled_last.npy') and os.path.exists(d+'/plus/signals.json') else 1)"; }
trained() { echo "import sys; from src.plus.cwse13b import training_done; sys.exit(0 if training_done('squad') else 1)"; }
scored() { summ $O/cwse_g/eval/squad_cwse13b/summary.json $O/cwse_probes/plus_probes/cwse13b/summary_test.json; }
if [ $MODE = retrytest ]; then   # test hook: one step through job() with stubbed qsub / qstat / qselect
  DL_EXTRA="${CWSE13B_SQUAD_DL_EXTRA:-0}"
  job "R test step" 0 0 "$(summ "$LOGDIR/retry_done")" "${CWSE13B_SQUAD_WT:-00:10:00}" "STAGES=dev_gen"
  log "RETRYTEST END dropped=$DROPPED"; exit 0
fi
model_ok() { echo "import os,sys,json,pathlib; os.environ['HF_HUB_OFFLINE']='1'
from huggingface_hub import snapshot_download
try:
    r=pathlib.Path(snapshot_download('$REPO', local_files_only=True)); wm=json.loads((r/'model.safetensors.index.json').read_text())['weight_map']
    sys.exit(0 if all((r/f).exists() for f in set(wm.values())) and (r/'tokenizer_config.json').exists() else 1)
except Exception:
    sys.exit(1)"; }
table_dropped() {   # Part A dropped: the table says "not run (compute)"
  if [ $CHECK_ONLY = 1 ]; then log "TB table (not run (compute)): would run"; return 0; fi
  run python scripts/cwse13b_squad_table.py --dropped
  log "ALL DONE: docs/cwse13b_squad_comparison.md (13B SQuAD not run (compute): deadline $(date -d @$DEADLINE '+%F %T %Z'); the seal stays closed)"
  exit 0
}

[ $CHECK_ONLY = 1 ] && log "queue now: $(my_jobs) job(s) of $USER" || wait_queue_empty
log "disk: $(free_gb) GB free (§28.0: ~15 GB needed for 980 new dev answers + 2,700 answers of compact features)"
for f in "$PJ" run_cwse13b.pbs configs/experiments/cwse13b.yaml src/plus/cwse13b.py src/plus/cwse.py src/plus/cwse13b_squad.py; do [ -s "$f" ] || die "missing $f"; done
run python scripts/test_cwse13b_squad.py --frozen-only            # the §25b files are unchanged (docs/cwse13b_squad_frozen_files.json)
if py "$(model_ok)"; then log "13B weights: in hf_cache ($REPO)"
elif [ $CHECK_ONLY = 1 ]; then log "13B weights: NOT in hf_cache; a real start stops here"
else die "$REPO weights are not complete in hf_cache"; fi
grep -q '^UNSEAL squad_cwse13b [0-9a-f]\{16\}$' "$PLAN" || die "$PLAN lacks the line UNSEAL squad_cwse13b <sha16> (§25b.3)"

if py "$(scored)"; then log "13B SQuAD already scored"
else
  # ---------------- dev + training (no sealed file is read here)
  log "==================== squad: development"
  cpu "S squad dev split (train 1,200 / val 300)" "$(summ ${C}__cwse13b/squad/split.json)" python -m src.plus.cwse13b devsplit --dataset squad
  job "DG squad: 1500 answers (§20 decoding; the 520 cached are kept) -> labels -> COMPACT features -> pooled + signals" 120 10 \
      "$(cached "$C"__cwse13b/squad 1500)" "$WT_DG" "STAGES=dev_gen"
  cpu "X squad 50-row label spot-check docs/manual_labels/cwse13b/cwse_check_squad.csv" "$(summ docs/manual_labels/cwse13b/cwse_check_squad.csv)" \
      python -m src.plus.cwse13b export --dataset squad
  job "P squad probes (SAPLMA, linear_last, linear_mean; 5 seeds)" 60 0 "$(summ $O/cwse_probes/plus_probes/summary_val.json)" 02:00:00 "STAGES=probes"
  job "T squad G (5 seeds) + eval_val" 300 0 "$(trained)" 08:00:00 "STAGES=train"
  [ $DROPPED = 1 ] && table_dropped

  # ---------------- FINAL stage: the sealed test opened once, every method scored once
  log "==================== squad: FINAL stage (sealed test)"
  if [ $CHECK_ONLY = 0 ]; then
    py "$(trained)" || die "squad training not finished: the sealed test stays closed"
    run python -m src.plus.cwse13b_squad sealcheck
    python -m src.plus.cwse13b_squad cwse_value >> "$LOG" 2>&1 || die "the CWSE 13B SQuAD value is not confirmed in §28 (line CWSE13B_SQUAD_CONFIRMED 0.xxx): the sealed test stays closed; dev + training are kept"
    log "F0 seal check + CWSE value confirmed: done"
  else
    log "F0 sealcheck + CWSE value confirmation: would run (CPU); now: $(python -m src.plus.cwse13b_squad cwse_value 2>&1 | tail -1)"
  fi
  DL_EXTRA=4                                      # the sealed step must leave time for the scoring job
  job "SG squad: open the seal squad_cwse13b -> 1200 sealed answers -> labels -> COMPACT features -> pooled" 120 8 \
      "$(cached "$C"__cwse13b_sealed/squad 1200)" "$WT_SG" "STAGES=sealed_gen,FRESH_MIN_GB=8"
  DL_EXTRA=0
  job "SC squad: G, SAPLMA, linear_last, linear_mean scored ONCE" 120 0 "$(scored)" "$WT_SC" "STAGES=score"
  [ $DROPPED = 1 ] && table_dropped
fi
in_time() { echo "import os,sys; f=['$O/cwse_g/eval/squad_cwse13b/summary.json','$O/cwse_probes/plus_probes/cwse13b/summary_test.json']; sys.exit(0 if all(os.path.exists(x) and os.path.getmtime(x) <= $DEADLINE for x in f) else 1)"; }
if [ $CHECK_ONLY = 1 ]; then log "TB table docs/cwse13b_squad_comparison.md: would run"; log "ALL DONE (--check)"; exit 0; fi
if py "$(in_time)"; then
  run python scripts/cwse13b_squad_table.py
  log "ALL DONE: docs/cwse13b_squad_comparison.md"
else
  run python scripts/cwse13b_squad_table.py --dropped
  log "ALL DONE: scored AFTER the deadline (§28.A): reported as 'not run (compute)' (docs/cwse13b_squad_comparison.md)"
fi
