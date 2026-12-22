#!/bin/bash
# §21 MLLM final waiter (prepared 2026-11-22 by Claude; STARTED BY THE USER). docs/beat_plan.md §21.
# 1. Blocks on the lock scripts/mllm_waiter.sh holds (flock, BLOCKING, on logs/.mllm_waiter.lock) and then requires the newest
#    real mllm_waiter log to end in ALL DONE (a STOPPED log stops this waiter with a message). Nothing is submitted before.
# 2. Stage 3: Mistral-7B-Instruct-v0.2 on the §20 pools (run_llm, COPIED from scripts/mllm_waiter.sh; that script is not sourced).
# 3. docs/final_config_mllm.md (validation only; UNSEAL lines), then per LLM (Qwen2, the stage-2 model, Mistral): sealed answers +
#    features (run_mllm_final.pbs sealed_gen) and every method scored once (score; TruthfulQA: CV fold tests).
# 4. Tables: docs/final_results_mllm.md.
# One PBS job at a time on the fixed slice; STOPS AT THE FIRST ERROR; finished steps are skipped on restart; every feature job
# is gated on free disk; log logs/mllm_final_waiter_<start>.log.
#
#   cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
#   nohup setsid bash scripts/mllm_final_waiter.sh > logs/mllm_final_waiter.nohup 2>&1 < /dev/null &
#   bash scripts/mllm_final_waiter.sh --check      # lock / status / step list only; waits for nothing, changes nothing
set -u -o pipefail
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
cd "$PROJ" || exit 1
MODE=run; [ "${1:-}" = "--check" ] && MODE=check; [ "${1:-}" = "--lock-test" ] && MODE=locktest
CHECK_ONLY=0; [ $MODE = check ] && CHECK_ONLY=1
LOGDIR="${MLLM_LOGDIR:-logs}"                    # tests point these at a scratch folder
LOCKF="${MLLM_LOCK:-logs/.mllm_waiter.lock}"
mkdir -p "$LOGDIR"
LOG="$LOGDIR/mllm_final_waiter_$(date +%Y%m%d_%H%M%S).log"
O="outputs"
EXPV=EXP=mllm
CFGF=configs/experiments/mllm.yaml
OFF="llm.offload_gpu_gib=8 llm.offload_skip_if_free_gib=1000"
GENOV="generation.batch_size=64 features.min_free_disk_gb=5 $OFF"
PROBES="saplma linear_last linear_mean"
CHOICE=logs/mllm_stage2_choice.txt
declare -A NANS=([triviaqa]=1500 [sciq]=1500 [halueval]=750 [truthfulqa]=817)
declare -A NSEAL=([triviaqa]=500 [sciq]=500 [halueval]=250)
declare -A MODEL_GB=([qwen2-7b-instruct]=16 [llama2-7b-chat]=14 [gemma2-9b-it]=19 [mistral-7b-instruct]=15)
JOB_PBS=run_experiment.pbs

log() { echo "$(date '+%F %T') $*" | tee -a "$LOG" >&2; }
die() { log "STOPPED: $*"; log "nothing after this step was run; fix the cause and start the waiter again (finished steps are skipped)"; exit 1; }
run() { log "RUN: $*"; "$@" >> "$LOG" 2>&1; local rc=$?; [ $rc -eq 0 ] || die "exit $rc from: $*"; }
py() { python -c "$1" >> "$LOG" 2>&1; }

# ---------------- 1. the running mllm_waiter.sh: its lock, then its log
exec 7> "$LOGDIR/.mllm_final_waiter.lock"
flock -n 7 || { echo "another mllm_final_waiter is running" >&2; exit 1; }
exec 8>> "$LOCKF"                                # append mode: the lock file is not truncated
prev_status() {   # status of the newest REAL (not --check) mllm_waiter log: ALLDONE | STOPPED | UNFINISHED | NONE
  python3 - "$LOGDIR" <<'EOF'
import sys, pathlib
logs = sorted(pathlib.Path(sys.argv[1]).glob("mllm_waiter_2*.log"))
real = [p for p in logs if p.read_text().splitlines() and "(--check" not in p.read_text().splitlines()[0]]
if not real:
    print("NONE -"); sys.exit()
t = real[-1].read_text().strip().splitlines()
st = ("STOPPED" if any("STOPPED:" in l for l in t) else
      "ALLDONE" if t and "ALL DONE:" in t[-1] and "(--check)" not in t[-1] else "UNFINISHED")
print(st, real[-1])
EOF
}
log "MLLM final waiter started (pid $$; mode $MODE); log $LOG"
if [ $MODE = check ]; then
  if flock -n 8; then log "lock $LOCKF: free now"; flock -u 8; else log "lock $LOCKF: HELD (mllm_waiter.sh running); a real start blocks here until it exits"; fi
  log "mllm_waiter status now: $(prev_status)"
else
  log "waiting for the lock $LOCKF (held by scripts/mllm_waiter.sh while it runs)"
  flock 8                                        # BLOCKING
  log "lock acquired: mllm_waiter.sh has exited"
  [ $MODE = locktest ] && { log "--lock-test: done"; exit 0; }
  read -r ST SLOG <<< "$(prev_status)"
  case "$ST" in
    ALLDONE) log "mllm_waiter.sh finished: ALL DONE ($SLOG)" ;;
    STOPPED) die "mllm_waiter.sh STOPPED ($SLOG): fix and finish it first (start it again; it skips finished steps); this waiter submitted nothing" ;;
    *) die "mllm_waiter.sh did not finish ($ST, $SLOG); this waiter submitted nothing" ;;
  esac
fi
source /apps/compilers/anaconda3/etc/profile.d/conda.sh && conda activate tracklgd || die "conda activate tracklgd failed"
export HF_HOME="$PROJ/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONPATH="$PROJ"

# ---------------- helpers COPIED from scripts/mllm_waiter.sh (job() also takes the PBS script from JOB_PBS)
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
    die "$2 needs $1 GB free on /Data4 (has ${fr} GB); nothing started (deletion list: docs/delete_lists/mllm_final_space.txt)"
  fi
  log "$2: disk ok (${fr} GB free >= $1 GB)"; return 0
}
job() {
  local name="$1" poll="$2" mingb="$3" chk="$4"; shift 4
  if py "$chk"; then log "$name: already done, skipped"; return 0; fi
  if [ "$mingb" -gt 0 ]; then gate "$mingb" "$name" || return 0; fi
  [ $CHECK_ONLY = 1 ] && { log "$name: would be submitted ($JOB_PBS)"; return 0; }
  wait_queue_empty
  local id; id=$(qsub "$@" "$JOB_PBS") || die "qsub failed for $name"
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
cached() {
  echo "import json,os,sys; d='$1'; i=json.load(open(d+'/index.json')) if os.path.exists(d+'/index.json') else {}; sys.exit(0 if i.get('n')==$2 and i.get('store_scope')=='all' and os.path.exists(d+'/plus/pooled_last.npy') and os.path.exists(d+'/plus/signals.json') else 1)"; }
model_ok() { echo "import os,sys; os.environ['HF_HUB_OFFLINE']='1'
from huggingface_hub import snapshot_download
import json, pathlib
try:
    r = pathlib.Path(snapshot_download('$1', local_files_only=True)); wm = json.loads((r/'model.safetensors.index.json').read_text())['weight_map']
    sys.exit(0 if all((r/f).exists() for f in set(wm.values())) and (r/'tokenizer_config.json').exists() else 1)
except Exception:
    sys.exit(1)"; }
repo_of() { python -c "from src.utils.config import load_config; print(load_config('$CFGF','sciq',['llm.preset=$1'])['llm']['repo_id'])"; }

run_llm() {   # COPY of scripts/mllm_waiter.sh run_llm (2026-11-22 12:13 version)
  local P="$1" R; R=$(repo_of "$P")
  log "==================== $P ($R)"
  if py "$(model_ok "$R")"; then log "D $P weights: already in hf_cache"
  else
    gate $(( ${MODEL_GB[$P]} + 5 )) "D $P weights download" || true
    if [ $CHECK_ONLY = 1 ]; then log "D $P weights: would be downloaded (~${MODEL_GB[$P]} GB)"
    else
      log "RUN: download $R"
      HF_TOKEN_PATH="$HOME/.cache/huggingface/token" python scripts/download_models.py --presets "$P" >> "$LOG" 2>&1 || die "download of $R failed"
      py "$(model_ok "$R")" || die "download of $R incomplete"
      log "D $P weights: done"
    fi
  fi
  local C=cache/${P}__mllm OV="llm.preset=$P"
  for ds in triviaqa sciq halueval; do
    cpu "S $P $ds split.json (train + val)" "$(summ $C/$ds/split.json)" \
        python -m src.plus.mllm split --dataset $ds --config $CFGF --override $OV
  done
  for ds in triviaqa sciq halueval truthfulqa; do
    local st="prepare generate extract plus_feats" extra="" chk; chk=$(cached $C/$ds ${NANS[$ds]})
    if [ $ds = truthfulqa ]; then
      st="prepare generate relabel_sets extract plus_feats"; extra=",LABEL_SETS=bleurt_diff=bleurt_diff"
      chk="import json,os,sys; d='$C/$ds'; i=json.load(open(d+'/index.json')) if os.path.exists(d+'/index.json') else {}; b=d+'/labels/bleurt_diff.json'; sys.exit(0 if i.get('n')==817 and i.get('store_scope')=='all' and os.path.exists(d+'/plus/pooled_last.npy') and os.path.exists(d+'/plus/signals.json') and os.path.exists(b) and len(json.load(open(b))['labels'])==817 else 1)"
    fi
    job "G $P $ds: answers -> labels -> full features -> pooled + signals (${NANS[$ds]})" 120 $(( ${NANS[$ds]} * 16 / 1000 + 10 )) "$chk" \
        -l walltime=06:00:00 -v DATASET=$ds,$EXPV,LLM=$P,STAGES="$st",EXTRA_OVERRIDES="$GENOV"$extra
  done
  for ds in triviaqa sciq; do
    cpu "V $P $ds 400-train view" "$(summ cache/${P}__mllm400/$ds/split.json)" \
        python -m src.plus.mllm view400 --dataset $ds --config $CFGF --override $OV
  done
  for ds in triviaqa sciq halueval truthfulqa; do
    local fo="" sfx=""; [ $ds = truthfulqa ] && fo=",FOLDS=0 1 2 3 4"
    local sizes="full"; [ $ds = triviaqa ] || [ $ds = sciq ] && sizes="full 400"
    for size in $sizes; do
      local tag="" s4=""; [ $size = 400 ] && { tag="cache_tag=mllm400"; s4=400; }
      local outs="" k; if [ $ds = truthfulqa ]; then for k in 0 1 2 3 4; do outs="$outs $O/$P/$ds/mllm_probes${s4}_f$k/plus_probes/summary_val.json"; done
                       else outs="$O/$P/$ds/mllm_probes$s4/plus_probes/summary_val.json"; fi
      job "P $P $ds probes ($size train)" 60 0 "$(summ $outs)" \
          -l walltime=04:00:00 -v DATASET=$ds,$EXPV,LLM=$P,RUN=mllm_probes$s4,STAGES=probes,PROBE_METHODS="$PROBES",EXTRA_OVERRIDES="$tag$fo"
      for m in r g; do
        local mo=""; [ $m = g ] && mo="graph.token_scope=answer"
        outs=""; if [ $ds = truthfulqa ]; then for k in 0 1 2 3 4; do outs="$outs $O/$P/$ds/mllm_$m${s4}_f$k/eval/$ds/summary_val.json"; done
                 else outs="$O/$P/$ds/mllm_$m$s4/eval/$ds/summary_val.json"; fi
        job "T $P $ds ${m^^} ($size train): train + eval_val, 5 seeds" 300 0 "$(val5 $outs)" \
            -l walltime=08:00:00 -v DATASET=$ds,$EXPV,LLM=$P,RUN=mllm_$m$s4,STAGES="train eval_val",EXTRA_OVERRIDES="$tag $mo$fo"
      done
    done
  done
  cpu "C $P validation table + Rule 1" "$(summ docs/mllm_validation_$P.md)" python -m src.plus.mllm table --config $CFGF --override $OV
}

score_outputs() {   # every scoring output of one LLM x dataset (run_mllm_final.pbs score)
  local P="$1" ds="$2" s="" k m arm
  if [ $ds = truthfulqa ]; then
    for k in 0 1 2 3 4; do s="$s $O/$P/$ds/mllm_g_f$k/eval/$ds/summary.json $O/$P/$ds/mllm_r_f$k/eval/$ds/summary.json $O/$P/$ds/mllm_probes_f$k/plus_probes/fresh/summary_test.json"; done
  else
    for arm in "" 400; do
      { [ -n "$arm" ] && [ $ds = halueval ]; } && continue
      s="$s $O/$P/$ds/mllm_g$arm/eval/${ds}_mllm/summary.json $O/$P/$ds/mllm_r$arm/eval/${ds}_mllm/summary.json $O/$P/$ds/mllm_probes$arm/plus_probes/mllm/summary_test.json"
    done
  fi
  echo "$s"
}
sealed_llm() {
  local P="$1" C=cache/${1}__mllm_sealed
  JOB_PBS=run_mllm_final.pbs
  log "==================== sealed stage: $P"
  for ds in triviaqa sciq halueval; do
    local gb=$(( ${NSEAL[$ds]} * 16 / 1000 + 10 ))
    job "SG $P $ds: sealed answers -> labels -> full features -> pooled + signals (${NSEAL[$ds]})" 120 $gb \
        "$(cached $C/$ds ${NSEAL[$ds]})" -l walltime=04:00:00 -v DATASET=$ds,LLM=$P,STAGES=sealed_gen,FRESH_MIN_GB=$gb
  done
  for ds in triviaqa sciq halueval truthfulqa; do
    job "SC $P $ds: every method scored once on the sealed test$([ $ds = truthfulqa ] && echo ' (5 CV fold tests)')" 120 0 \
        "$(summ $(score_outputs $P $ds))" -l walltime=06:00:00 -v DATASET=$ds,LLM=$P,STAGES=score
  done
  JOB_PBS=run_experiment.pbs
}

# ---------------- 2. stage 3: Mistral on the §20 pools
log "disk: $(free_gb) GB free (§21.7: this waiter ~128 GB: Mistral ~73, sealed ~55; deletion list docs/delete_lists/mllm_final_space.txt)"
[ -s "$CFGF" ] && [ -s run_mllm_final.pbs ] || die "missing $CFGF or run_mllm_final.pbs"
for f in data/plus/triviaqa_mllm_ids.json data/plus/sciq_mllm_ids.json data/plus/halueval_mllm_ids.json; do [ -s "$f" ] || die "missing $f"; done
if [ -s "$CHOICE" ]; then STAGE2=$(cat "$CHOICE"); log "stage-2 model: $STAGE2 ($CHOICE)"
elif [ $CHECK_ONLY = 1 ]; then STAGE2=llama2-7b-chat; log "stage-2 model: not chosen yet (mllm_waiter.sh writes $CHOICE when stage 2 starts); listing with $STAGE2"
else die "$CHOICE missing although mllm_waiter.sh finished"; fi
run_llm mistral-7b-instruct

# ---------------- 3. declaration (validation only), then the sealed stage
cpu "F declaration docs/final_config_mllm.md (validation only; 3 UNSEAL lines)" "$(summ docs/final_config_mllm.md docs/final_config_mllm.json)" \
    python scripts/make_final_config_mllm.py --write
if [ $CHECK_ONLY = 0 ]; then
  [ "$(grep -c '^UNSEAL \(triviaqa\|sciq\|halueval\)_mllm [0-9a-f]\{16\}$' docs/final_config_mllm.md)" = 3 ] || die "docs/final_config_mllm.md lacks its 3 UNSEAL lines"
fi
for P in qwen2-7b-instruct "$STAGE2" mistral-7b-instruct; do sealed_llm "$P"; done

# ---------------- 4. tables
cpu "TB tables docs/final_results_mllm.md" "$(summ docs/final_results_mllm.json docs/final_results_mllm.md)" python scripts/final_tables_mllm.py
log "ALL DONE$([ $CHECK_ONLY = 1 ] && echo ' (--check)'): docs/final_config_mllm.md, docs/final_results_mllm.md"
