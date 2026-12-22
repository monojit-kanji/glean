#!/bin/bash
# §20 MLLM waiter (prepared 2026-11-22 by Claude; STARTED BY THE USER). docs/beat_plan.md §20.
# Waits until qstat shows no job of the user, then submits ONE PBS job at a time on the fixed slice (run_experiment.pbs /
# pbs_gpu_policy.sh), forced CPU offload for every LLM job; STOPS AT THE FIRST ERROR; logs to logs/mllm_waiter_<start>.log.
# A step whose result already exists is skipped, so after a stop the same command continues with the failed step.
#
#   cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
#   nohup setsid bash scripts/mllm_waiter.sh > logs/mllm_waiter.nohup 2>&1 < /dev/null &
#   bash scripts/mllm_waiter.sh --check      # preconditions + the step list; submits, downloads and changes nothing
#
# Order: C0 pools + sealed test ids (once, ids only); then per LLM (stage 1 Qwen2-7B-Instruct; stage 2 Llama-2-7b-chat if its
# gated access is granted AT THAT MOMENT, else Gemma-2-9b-it):
#   D  download the weights (login node; HF token from ~/.cache/huggingface/token, never printed)
#   S  split.json for TriviaQA / SciQ / HaluEval (train + val only)
#   G  one job per dataset: answers (+ labels) -> FULL features -> pooled states + certainty signals
#   V  400-train views (TriviaQA, SciQ)
#   P  probes (SAPLMA, linear last / mean): full train and 400
#   T  R (full graph) and G (AnsGraph) training + validation: full train and 400 (TruthfulQA: 5 CV folds)
#   C  validation table + Rule 1 -> docs/mllm_validation_<preset>.md
# NOT here: sealed-test answers, features or scoring (a separate, later waiter).
set -u -o pipefail
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
cd "$PROJ" || exit 1
CHECK_ONLY=0; [ "${1:-}" = "--check" ] && CHECK_ONLY=1
mkdir -p logs
LOG="logs/mllm_waiter_$(date +%Y%m%d_%H%M%S).log"
O="outputs"
EXPV=EXP=mllm
CFGF=configs/experiments/mllm.yaml
OFF="llm.offload_gpu_gib=8 llm.offload_skip_if_free_gib=1000"
GENOV="generation.batch_size=64 features.min_free_disk_gb=5 $OFF"
PROBES="saplma linear_last linear_mean"
STAGE1=qwen2-7b-instruct
CHOICE=logs/mllm_stage2_choice.txt
declare -A NANS=([triviaqa]=1500 [sciq]=1500 [halueval]=750 [truthfulqa]=817)
declare -A MODEL_GB=([qwen2-7b-instruct]=16 [llama2-7b-chat]=14 [gemma2-9b-it]=19)

log() { echo "$(date '+%F %T') $*" | tee -a "$LOG" >&2; }
die() { log "STOPPED: $*"; log "nothing after this step was run; fix the cause and start the waiter again (finished steps are skipped)"; exit 1; }
run() { log "RUN: $*"; "$@" >> "$LOG" 2>&1; local rc=$?; [ $rc -eq 0 ] || die "exit $rc from: $*"; }
py() { python -c "$1" >> "$LOG" 2>&1; }            # a check: exit 0 = holds

exec 9> "$PROJ/logs/.mllm_waiter.lock"
flock -n 9 || { echo "another mllm_waiter is running" >&2; exit 1; }
source /apps/compilers/anaconda3/etc/profile.d/conda.sh && conda activate tracklgd || die "conda activate tracklgd failed"
export HF_HOME="$PROJ/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONPATH="$PROJ"

qattr() { qstat -x -f "$1" 2>/dev/null | awk -F' = ' -v k="$2" '$1 ~ "^ *"k"$" {print $2}'; }
my_jobs() { qselect -u "$USER" -s QRHE 2>/dev/null | wc -l; }
wait_queue_empty() {       # §20.5: wait (never stop) until the user has no queued / running / held job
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
  [ "${es:-x}" = 0 ] || die "$name ($id) did not exit 0 (see logs/*_${id%%.*}.master.out and .err)"
}
free_gb() { df -BG --output=avail "$PROJ" | tail -1 | tr -dc 0-9; }
gate() {   # gate <GB> <what>
  local fr; fr=$(free_gb)
  if [ "$fr" -lt "$1" ]; then
    [ $CHECK_ONLY = 1 ] && { log "$2: would STOP now: ${fr} GB free < $1 GB needed (run the A20 deletions first)"; return 1; }
    die "$2 needs $1 GB free on /Data4 (has ${fr} GB); nothing started"
  fi
  log "$2: disk ok (${fr} GB free >= $1 GB)"; return 0
}
# job <name> <poll s> <min free GB> <check python> <qsub args...>
job() {
  local name="$1" poll="$2" mingb="$3" chk="$4"; shift 4
  if py "$chk"; then log "$name: already done, skipped"; return 0; fi
  if [ "$mingb" -gt 0 ]; then gate "$mingb" "$name" || return 0; fi
  [ $CHECK_ONLY = 1 ] && { log "$name: would be submitted"; return 0; }
  wait_queue_empty
  local id; id=$(qsub "$@" run_experiment.pbs) || die "qsub failed for $name"
  log "submitted $name: $id"
  wait_job "$id" "$name" "$poll"
  py "$chk" || die "$name finished with exit 0 but its result check fails"
  log "$name: done"
}
cpu() {   # cpu <name> <check python> <command...>
  local name="$1" chk="$2"; shift 2
  if py "$chk"; then log "$name: already done, skipped"; return 0; fi
  [ $CHECK_ONLY = 1 ] && { log "$name: would run (CPU)"; return 0; }
  run "$@"; py "$chk" || die "$name ran but its result check fails"; log "$name: done"
}
summ() { echo "import pathlib,sys; sys.exit(0 if all(pathlib.Path(p).exists() for p in '$*'.split()) else 1)"; }
val5() { echo "import json,math,sys,pathlib; ok=all(pathlib.Path(f).exists() and len(json.load(open(f))['val_auroc']['values'])==5 and all(map(math.isfinite,json.load(open(f))['val_auroc']['values'])) for f in '$*'.split()); sys.exit(0 if ok else 1)"; }
cached() {  # cached <dir> <n>: full features + pooled states + signals for n answers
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
gated_ok() {   # config.json only (§20.1); the token is read from the user's login file and never printed
  env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE HF_TOKEN_PATH="$HOME/.cache/huggingface/token" python - "$1" <<'EOF' >> "$LOG" 2>&1
import os, sys, tempfile
for v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):   # huggingface_hub honours all of them
    os.environ.pop(v, None)
from huggingface_hub import hf_hub_download
try:
    hf_hub_download(sys.argv[1], "config.json", local_dir=tempfile.mkdtemp())
    print(f"gated access check: {sys.argv[1]} OK")
except Exception as e:
    print(f"gated access check: {sys.argv[1]} NOT available ({type(e).__name__})"); sys.exit(1)
EOF
}

run_llm() {   # the whole stage for one preset
  local P="$1" R; R=$(repo_of "$P")
  log "==================== $P ($R)"
  # D: weights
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
  # S: splits
  for ds in triviaqa sciq halueval; do
    cpu "S $P $ds split.json (train + val)" "$(summ $C/$ds/split.json)" \
        python -m src.plus.mllm split --dataset $ds --config $CFGF --override $OV
  done
  # G: answers, labels, features, pooled states, signals (one job per dataset)
  for ds in triviaqa sciq halueval truthfulqa; do
    local st="prepare generate extract plus_feats" extra="" chk; chk=$(cached $C/$ds ${NANS[$ds]})
    if [ $ds = truthfulqa ]; then
      st="prepare generate relabel_sets extract plus_feats"; extra=",LABEL_SETS=bleurt_diff=bleurt_diff"
      chk="import json,os,sys; d='$C/$ds'; i=json.load(open(d+'/index.json')) if os.path.exists(d+'/index.json') else {}; b=d+'/labels/bleurt_diff.json'; sys.exit(0 if i.get('n')==817 and i.get('store_scope')=='all' and os.path.exists(d+'/plus/pooled_last.npy') and os.path.exists(d+'/plus/signals.json') and os.path.exists(b) and len(json.load(open(b))['labels'])==817 else 1)"
    fi
    job "G $P $ds: answers -> labels -> full features -> pooled + signals (${NANS[$ds]})" 120 $(( ${NANS[$ds]} * 16 / 1000 + 10 )) "$chk" \
        -l walltime=06:00:00 -v DATASET=$ds,$EXPV,LLM=$P,STAGES="$st",EXTRA_OVERRIDES="$GENOV"$extra
  done
  # V: 400-train views
  for ds in triviaqa sciq; do
    cpu "V $P $ds 400-train view" "$(summ cache/${P}__mllm400/$ds/split.json)" \
        python -m src.plus.mllm view400 --dataset $ds --config $CFGF --override $OV
  done
  # P: probes; T: R and G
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

log "MLLM waiter started (pid $$); log $LOG$([ $CHECK_ONLY = 1 ] && echo ' (--check: nothing is submitted, downloaded or changed)')"
log "disk: $(free_gb) GB free (plan §20.6: ~80-90 GB per LLM incl. weights; gates before every download and every feature job)"
[ -d hf_cache/hub/models--lucadiliello--BLEURT-20 ] || die "BLEURT-20 checkpoint not in hf_cache (TruthfulQA bleurt_diff)"
[ -s "$HOME/.cache/huggingface/token" ] || die "no Hugging Face login token (~/.cache/huggingface/token)"
for f in docs/fresh_test_ids/truthfulqa_cv_folds.json run_experiment.pbs $CFGF; do [ -s "$f" ] || die "missing $f"; done
wait_queue_empty_check() { [ $CHECK_ONLY = 1 ] && { log "queue: $(my_jobs) job(s) of $USER now (the waiter waits until 0)"; return 0; }; wait_queue_empty; }
wait_queue_empty_check
cpu "C0 MLLM pools + sealed test ids (TriviaQA, SciQ, HaluEval; ids only)" \
    "$(summ data/plus/triviaqa_mllm_ids.json data/plus/sciq_mllm_ids.json data/plus/halueval_mllm_ids.json docs/fresh_test_ids/triviaqa_mllm.json docs/fresh_test_ids/sciq_mllm.json docs/fresh_test_ids/halueval_mllm.json)" \
    python scripts/make_mllm_pools.py
[ -e data/plus/sciq_mllm_ids.json ] && run python scripts/make_mllm_pools.py --check

run_llm $STAGE1
log "stage 1 ($STAGE1) finished"
[ $CHECK_ONLY = 1 ] || wait_queue_empty
# stage 2 (§20.1): Llama-2 if gated access is granted now, else Gemma-2; the choice is kept for restarts
if [ -s "$CHOICE" ]; then STAGE2=$(cat "$CHOICE"); log "stage 2: $STAGE2 (chosen earlier, $CHOICE)"
elif gated_ok meta-llama/Llama-2-7b-chat-hf; then STAGE2=llama2-7b-chat
else gated_ok google/gemma-2-9b-it || die "neither Llama-2 nor Gemma-2 is accessible"; STAGE2=gemma2-9b-it; fi
if [ $CHECK_ONLY = 1 ]; then log "stage 2 would be: $STAGE2 (decided again when stage 2 starts)"
else [ -s "$CHOICE" ] || echo "$STAGE2" > "$CHOICE"; log "stage 2 model: $STAGE2"; fi
run_llm "$STAGE2"
log "ALL DONE$([ $CHECK_ONLY = 1 ] && echo ' (--check)'): docs/mllm_validation_${STAGE1}.md, docs/mllm_validation_${STAGE2}.md"
