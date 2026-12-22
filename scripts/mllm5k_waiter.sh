#!/bin/bash
# §22 5k-train TriviaQA waiter (prepared 2026-11-22 by Claude; STARTED BY THE USER). docs/beat_plan.md §22.
# 1. Blocks on the lock scripts/mllm_final_waiter.sh holds (flock, BLOCKING, on logs/.mllm_final_waiter.lock), then requires the
#    newest REAL mllm_final_waiter log to end in ALL DONE (STOPPED or unfinished -> stop with a message; nothing submitted).
# 2. Per LLM (Qwen2, the stage-2 model, Mistral): the 3,800 new questions -> answers + labels -> COMPACT features -> pooled +
#    signals (run_experiment.pbs, cache <P>__mllm5kadd); the 5k view (CPU); probes and G on the view (train + eval_val, 5 seeds);
#    the FULL-vs-COMPACT graph check; then G5k / SAPLMA5k / linear 5k scored ONCE on the §20 TriviaQA sealed test (run_mllm5k.pbs).
# 3. Tables: docs/final_results_mllm5k.md (scripts/final_tables_mllm5k.py).
# One PBS job at a time on the fixed slice; STOPS AT THE FIRST ERROR; finished steps are skipped on restart; feature jobs are
# disk-gated; log logs/mllm5k_waiter_<start>.log. Every qsub -v value is ONE quoted argument (submit()): values hold spaces.
#
#   cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
#   nohup setsid bash scripts/mllm5k_waiter.sh > logs/mllm5k_waiter.nohup 2>&1 < /dev/null &
#   bash scripts/mllm5k_waiter.sh --check      # lock / status / step list only; waits for nothing, changes nothing
set -u -o pipefail
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
cd "$PROJ" || exit 1
MODE=run
case "${1:-}" in --check) MODE=check ;; --lock-test) MODE=locktest ;; --argv-test) MODE=argvtest ;; esac
CHECK_ONLY=0; [ $MODE = check ] && CHECK_ONLY=1
LOGDIR="${MLLM_LOGDIR:-logs}"                    # tests point these at a scratch folder
LOCKF="${MLLM5K_LOCK:-logs/.mllm_final_waiter.lock}"
QSUB="${MLLM5K_QSUB:-qsub}"                      # tests replace qsub by a stub that records its argv
mkdir -p "$LOGDIR"
LOG="$LOGDIR/mllm5k_waiter_$(date +%Y%m%d_%H%M%S).log"
O="outputs"
CFGF=configs/experiments/mllm.yaml
OFF="llm.offload_gpu_gib=8 llm.offload_skip_if_free_gib=1000"
GENOV="generation.batch_size=64 features.min_free_disk_gb=5 $OFF"      # = the §20 / §21 generation overrides
PROBES="saplma linear_last linear_mean"
CHOICE=logs/mllm_stage2_choice.txt
declare -A GBK=([qwen2-7b-instruct]=1 [llama2-7b-chat]=3 [gemma2-9b-it]=3 [mistral-7b-instruct]=5)   # GB per 1,000 compact answers

log() { echo "$(date '+%F %T') $*" | tee -a "$LOG" >&2; }
die() { log "STOPPED: $*"; log "nothing after this step was run; fix the cause and start the waiter again (finished steps are skipped)"; exit 1; }
run() { log "RUN: $*"; "$@" >> "$LOG" 2>&1; local rc=$?; [ $rc -eq 0 ] || die "exit $rc from: $*"; }
py() { python -c "$1" >> "$LOG" 2>&1; }

submit() {   # submit <pbs script> <walltime> <-v value>: the -v value is ONE argument (it may hold spaces, e.g. "FOLDS=0 1 2 3 4")
  local pbs="$1" wt="$2" vars="$3"
  "$QSUB" -l "walltime=$wt" -v "$vars" "$pbs"
}
if [ $MODE = argvtest ]; then   # test hook: one submission through submit() with TruthfulQA-style values (QSUB is a stub)
  submit run_experiment.pbs 00:10:00 "DATASET=truthfulqa,EXP=mllm,LLM=qwen2-7b-instruct,STAGES=train eval_val,EXTRA_OVERRIDES=cache_tag=mllm5k graph.token_scope=answer,FOLDS=0 1 2 3 4"
  exit $?
fi

# ---------------- 1. the running mllm_final_waiter.sh: its lock, then its log
exec 7> "$LOGDIR/.mllm5k_waiter.lock"
flock -n 7 || { echo "another mllm5k_waiter is running" >&2; exit 1; }
exec 8>> "$LOCKF"                                # append mode: the lock file is not truncated
prev_status() {   # status of the newest REAL (mode run) mllm_final_waiter log: ALLDONE | STOPPED | UNFINISHED | NONE
  python3 - "$LOGDIR" <<'EOF'
import sys, pathlib
logs = sorted(pathlib.Path(sys.argv[1]).glob("mllm_final_waiter_2*.log"))
real = [p for p in logs if p.read_text().splitlines() and "mode run)" in p.read_text().splitlines()[0]]
if not real:
    print("NONE -"); sys.exit()
t = real[-1].read_text().strip().splitlines()
st = ("STOPPED" if any("STOPPED:" in l for l in t) else
      "ALLDONE" if t and "ALL DONE:" in t[-1] and "(--check)" not in t[-1] else "UNFINISHED")
print(st, real[-1])
EOF
}
log "MLLM 5k waiter started (pid $$; mode $MODE); log $LOG"
if [ $MODE = check ]; then
  if flock -n 8; then log "lock $LOCKF: free now"; flock -u 8; else log "lock $LOCKF: HELD (mllm_final_waiter.sh running); a real start blocks here until it exits"; fi
  log "mllm_final_waiter status now: $(prev_status)"
else
  log "waiting for the lock $LOCKF (held by scripts/mllm_final_waiter.sh while it runs)"
  flock 8                                        # BLOCKING
  log "lock acquired: mllm_final_waiter.sh has exited"
  [ $MODE = locktest ] && { log "--lock-test: done"; exit 0; }
  read -r ST SLOG <<< "$(prev_status)"
  case "$ST" in
    ALLDONE) log "mllm_final_waiter.sh finished: ALL DONE ($SLOG)" ;;
    STOPPED) die "mllm_final_waiter.sh STOPPED ($SLOG): fix and finish it first (start it again; it skips finished steps); this waiter submitted nothing" ;;
    *) die "mllm_final_waiter.sh did not finish ($ST, $SLOG); this waiter submitted nothing" ;;
  esac
  for f in docs/final_config_mllm.md docs/final_results_mllm.json; do [ -s "$f" ] || die "$f missing although mllm_final_waiter.sh finished"; done
fi
source /apps/compilers/anaconda3/etc/profile.d/conda.sh && conda activate tracklgd || die "conda activate tracklgd failed"
export HF_HOME="$PROJ/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONPATH="$PROJ"

# ---------------- helpers (as scripts/mllm_final_waiter.sh; job() submits through submit())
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
  [ "${es:-x}" = 0 ] || die "$name ($id) did not exit 0 (see logs/*${id%%.*}*.out and .err)"
}
free_gb() { df -BG --output=avail "$PROJ" | tail -1 | tr -dc 0-9; }
gate() {
  local fr; fr=$(free_gb)
  if [ "$fr" -lt "$1" ]; then
    [ $CHECK_ONLY = 1 ] && { log "$2: would STOP now: ${fr} GB free < $1 GB needed"; return 1; }
    die "$2 needs $1 GB free on /Data4 (has ${fr} GB); nothing started (deletion list: docs/delete_lists/mllm5k_space.txt)"
  fi
  log "$2: disk ok (${fr} GB free >= $1 GB)"; return 0
}
job() {   # job <name> <poll s> <min free GB> <done check> <pbs script> <walltime> <-v value>
  local name="$1" poll="$2" mingb="$3" chk="$4" pbs="$5" wt="$6" vars="$7"
  if py "$chk"; then log "$name: already done, skipped"; return 0; fi
  if [ "$mingb" -gt 0 ]; then gate "$mingb" "$name" || return 0; fi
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
summ() { echo "import pathlib,sys; sys.exit(0 if all(pathlib.Path(p).exists() for p in '$*'.split()) else 1)"; }
val5() { echo "import json,math,sys,pathlib; ok=all(pathlib.Path(f).exists() and len(json.load(open(f))['val_auroc']['values'])==5 and all(map(math.isfinite,json.load(open(f))['val_auroc']['values'])) for f in '$*'.split()); sys.exit(0 if ok else 1)"; }
addcache() { echo "import json,os,sys; d='cache/$1__mllm5kadd/triviaqa'; i=json.load(open(d+'/index.json')) if os.path.exists(d+'/index.json') else {}; sys.exit(0 if i.get('n')==3800 and i.get('store_scope')=='answer' and os.path.exists(d+'/plus/pooled_last.npy') and os.path.exists(d+'/plus/pooled_mean.npy') and os.path.exists(d+'/plus/signals.json') else 1)"; }
nq() { echo "import sys; p='data/processed/triviaqa__mllm5kadd/questions.jsonl'; import os; sys.exit(0 if os.path.exists(p) and sum(1 for l in open(p) if l.strip())==3800 else 1)"; }
viewok() { echo "import sys; from src.plus.mllm5k import view_complete; sys.exit(0 if view_complete('$1') else 1)"; }
eqok() { echo "import json,sys,os; f='logs/mllm5k_equiv_$1.json'; sys.exit(0 if os.path.exists(f) and json.load(open(f))['all_equal'] else 1)"; }
sealedok() { echo "import json,os,sys; d='cache/$1__mllm_sealed/triviaqa'; i=json.load(open(d+'/index.json')) if os.path.exists(d+'/index.json') else {}; sys.exit(0 if i.get('n')==500 and i.get('store_scope')=='all' else 1)"; }

arm5k() {
  local P="$1" R="$O/$1/triviaqa"
  log "==================== 5k arm: $P"
  cpu "S $P split of the 3,800 (cache ${P}__mllm5kadd)" "$(summ cache/${P}__mllm5kadd/triviaqa/split.json)" \
      python -m src.plus.mllm5k split --preset "$P"
  cpu "Q questions of the 3,800 (data/processed/triviaqa__mllm5kadd; the same for every LLM)" "$(nq)" \
      python -m src.plus.mllm5k run src.data.prepare --dataset triviaqa --config "$CFGF" \
      --override llm.preset="$P" cache_tag=mllm5kadd dataset.pool=mllm5k_triviaqa "dataset.a16_blocks=[add3800]"
  job "G $P triviaqa: 3,800 answers -> labels -> COMPACT features -> pooled + signals" 120 $(( 38 * ${GBK[$P]} / 10 + 15 )) \
      "$(addcache "$P")" run_experiment.pbs 06:00:00 \
      "DATASET=triviaqa,EXP=mllm,LLM=$P,STAGES=generate extract plus_feats,EXTRA_OVERRIDES=cache_tag=mllm5kadd features.store_scope=answer $GENOV"
  if [ $CHECK_ONLY = 0 ] || py "$(addcache "$P")"; then gate 6 "V $P 5k view" || true; fi
  cpu "V $P 5k view (cache ${P}__mllm5k: §20 1,200 + 3,800 train, §20 val)" "$(viewok "$P")" python -m src.plus.mllm5k view --preset "$P"
  job "P $P triviaqa probes (5k train)" 60 0 "$(summ $R/mllm_probes5k/plus_probes/summary_val.json)" run_experiment.pbs 04:00:00 \
      "DATASET=triviaqa,EXP=mllm,LLM=$P,RUN=mllm_probes5k,STAGES=probes,PROBE_METHODS=$PROBES,EXTRA_OVERRIDES=cache_tag=mllm5k"
  job "T $P triviaqa G (5k train): train + eval_val, 5 seeds" 300 0 "$(val5 $R/mllm_g5k/eval/triviaqa/summary_val.json)" \
      run_experiment.pbs 10:00:00 \
      "DATASET=triviaqa,EXP=mllm,LLM=$P,RUN=mllm_g5k,STAGES=train eval_val,EXTRA_OVERRIDES=cache_tag=mllm5k graph.token_scope=answer"
  cpu "E $P FULL vs COMPACT graph check (8 cached §20 validation answers)" "$(eqok "$P")" \
      python -m src.plus.mllm5k equiv --preset "$P" --out "logs/mllm5k_equiv_$P.json"
  if [ $CHECK_ONLY = 0 ]; then py "$(sealedok "$P")" || die "cache/${P}__mllm_sealed/triviaqa is not the complete sealed cache (500, full)"; fi
  job "SC $P triviaqa: G5k, SAPLMA5k, linear_last5k, linear_mean5k scored ONCE on the §20 sealed test" 120 0 \
      "$(summ $R/mllm_g5k/eval/triviaqa_mllm/summary.json $R/mllm_probes5k/plus_probes/mllm/summary_test.json)" \
      run_mllm5k.pbs 02:00:00 "LLM=$P,STAGES=score"
}

# ---------------- 2. the 5k arm per LLM
log "disk: $(free_gb) GB free (§22: ~45 GB for this waiter: Qwen2 ~8, Llama-2 ~13, Mistral ~21; deletion list docs/delete_lists/mllm5k_space.txt)"
for f in "$CFGF" run_mllm5k.pbs data/plus/triviaqa_mllm5k_ids.json data/plus/triviaqa_mllm_ids.json src/plus/mllm5k.py; do [ -s "$f" ] || die "missing $f"; done
if [ -s "$CHOICE" ]; then STAGE2=$(cat "$CHOICE"); log "stage-2 model: $STAGE2 ($CHOICE)"
elif [ $CHECK_ONLY = 1 ]; then STAGE2=llama2-7b-chat; log "stage-2 model: not chosen yet; listing with $STAGE2"
else die "$CHOICE missing"; fi
for P in qwen2-7b-instruct "$STAGE2" mistral-7b-instruct; do arm5k "$P"; done

# ---------------- 3. tables
cpu "TB tables docs/final_results_mllm5k.md" "$(summ docs/final_results_mllm5k.json docs/final_results_mllm5k.md)" python scripts/final_tables_mllm5k.py
log "ALL DONE$([ $CHECK_ONLY = 1 ] && echo ' (--check)'): docs/final_results_mllm5k.md"
