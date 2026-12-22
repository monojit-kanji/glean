#!/bin/bash
# A17/A18 waiter (prepared 2026-11-20 by Claude; STARTED BY THE USER). Runs the whole A17 (SciQ data scaling) and A18
# (TriviaQA G40k transfer) chain, ONE PBS job at a time, and STOPS AT THE FIRST ERROR. Every step is logged to
# logs/a17_a18_waiter_<start>.log. Each step first checks whether its result already exists and then skips it, so after a
# stop the same command can simply be started again (it continues with the failed step).
#
#   cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
#   nohup setsid bash scripts/a17_a18_waiter.sh > logs/a17_a18_waiter.nohup 2>&1 < /dev/null &
#   bash scripts/a17_a18_waiter.sh --check      # preconditions only; submits and changes nothing
#
# Order (beat_plan.md §17 A17.6): TruthfulQA A18 first (cheap, most informative), then SciQ.
#   T1 extract TruthfulQA features (817, full)   T2 zero-shot folders (CPU)   T3 A18a ZS: eval_val + eval_test, 5 folds
#   T4 A18b FT: train + eval_val + eval_test, 5 folds   T5 TruthfulQA tables (CPU)
#   S1 A17 answers (8,500, fuzzy)   S2 compact features   S3/S4 views 5k, 7k5   S5 zero-shot folder (CPU)   S6 A18a ZS eval_val
#   S7 extract old SciQ short (1,000, full; 13 Nov models' validation)   S8 G5k   S9 SP5k   S10 G7k5   S11 SP7k5   S12 A18b FT7k5
#   S13 rule 1 -> final_config_a17.md (UNSEAL)   S14 fresh_gen fresh_a17 (full features)   S15 every scoring job once
#   S16 SciQ tables (CPU)
set -u -o pipefail
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
cd "$PROJ" || exit 1
CHECK_ONLY=0; [ "${1:-}" = "--check" ] && CHECK_ONLY=1
mkdir -p logs
LOG="logs/a17_a18_waiter_$(date +%Y%m%d_%H%M%S).log"
O="outputs/mistral-7b-instruct"
PS=EXP=plus_short
OFF="llm.offload_gpu_gib=8 llm.offload_skip_if_free_gib=1000"
TL="labels.set=bleurt_diff labels.method=bleurt_diff"
ANSG="graph.token_scope=answer"
INIT="train.init_from=outputs/mistral-7b-instruct/triviaqa/a16_g40k/seed{seed}/best.pt"
A17="graph.token_scope=answer features.store_scope=answer dataset.fresh_set=fresh_a17"

log() { echo "$(date '+%F %T') $*" | tee -a "$LOG" >&2; }
die() { log "STOPPED: $*"; log "nothing after this step was run; fix the cause and start the waiter again (finished steps are skipped)"; exit 1; }
run() { log "RUN: $*"; "$@" >> "$LOG" 2>&1; local rc=$?; [ $rc -eq 0 ] || die "exit $rc from: $*"; }
py() { python -c "$1" >> "$LOG" 2>&1; }            # a check: exit 0 = holds

exec 9> "$PROJ/logs/.a17_a18_waiter.lock"
flock -n 9 || { echo "another a17_a18_waiter is running" >&2; exit 1; }
source /apps/compilers/anaconda3/etc/profile.d/conda.sh && conda activate tracklgd || die "conda activate tracklgd failed"
export HF_HOME="$PROJ/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2

qattr() { qstat -x -f "$1" 2>/dev/null | awk -F' = ' -v k="$2" '$1 ~ "^ *"k"$" {print $2}'; }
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
# job <name> <poll s> <check python> <qsub args...>: skip if the check holds; else submit, wait (exit 0), re-check
job() {
  local name="$1" poll="$2" chk="$3"; shift 3
  if py "$chk"; then log "$name: already done, skipped"; return 0; fi
  [ $CHECK_ONLY = 1 ] && { log "$name: would be submitted"; return 0; }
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
nfeat() { echo "import pathlib,sys; n=sum(1 for _ in pathlib.Path('$1').glob('*.pt')); sys.exit(0 if n == $2 else 1)"; }
summ() { echo "import pathlib,sys; sys.exit(0 if all(pathlib.Path(p).exists() for p in '$*'.split()) else 1)"; }
folds() { local r="$1" f="$2" s=""; for k in 0 1 2 3 4; do s="$s $O/truthfulqa/${r}_f$k/eval/truthfulqa/$f"; done; echo "$s"; }
val5() { echo "import json,math,sys; v=json.load(open('$1'))['val_auroc']['values']; sys.exit(0 if len(v)==5 and all(map(math.isfinite,v)) else 1)"; }

log "A17/A18 waiter started (pid $$); log $LOG$([ $CHECK_ONLY = 1 ] && echo ' (--check: nothing is submitted or changed)')"
# preconditions
for s in 0 1 2 3 4; do [ -s "$O/triviaqa/a16_g40k/seed$s/best.pt" ] || die "G40k seed $s checkpoint missing"; done
[ -s docs/fresh_test_ids/sciq_fresh_a17.json ] && [ -s data/plus/sciq_a17_ids.json ] || die "A17 pool / sealed set missing"
grep -q '"fresh_set": "fresh_a17"' docs/fresh_test_ids/access_log.jsonl && [ ! -e docs/final_config_a17.md ] && die "fresh_a17 was opened without docs/final_config_a17.md"
patch -p1 -R --dry-run -s < patches/a16_after_W/01_eval_without_train_features.diff > /dev/null 2>&1 || die "patch 01 is not applied"
log "disk: $(df -BG /Data4 | tail -1 | awk '{print $4}') free (plan: about 85 GB)"
run python scripts/make_final_config_a17.py --selftest

# ---------------- TruthfulQA (A18)
job "T1 extract TruthfulQA features (817)" 60 "$(nfeat cache/mistral-7b-instruct__short/truthfulqa/features 817)" \
    -v DATASET=truthfulqa,$PS,STAGES=extract,EXTRA_OVERRIDES="$OFF features.min_free_disk_gb=5"
cpu "T2 TruthfulQA zero-shot folders" "$(summ $(for k in 0 1 2 3 4; do echo $O/truthfulqa/a18_zs_g40k_f$k/seed4/best.pt; done))" \
    python scripts/a18_zero_shot_runs.py truthfulqa
job "T3 A18a TruthfulQA zero-shot (5 folds, val + test)" 60 "$(summ $(folds a18_zs_g40k summary.json) $(folds a18_zs_g40k summary_val.json))" \
    -v DATASET=truthfulqa,$PS,RUN=a18_zs_g40k,FOLDS="0 1 2 3 4",EXTRA_OVERRIDES="$TL $ANSG",STAGES="eval_val eval_test"
job "T4 A18b TruthfulQA fine-tuned (5 folds x 5 seeds, val + test)" 300 "$(summ $(folds a18_ft_g40k summary.json) $(folds a18_ft_g40k summary_val.json))" \
    -l walltime=08:00:00 -v DATASET=truthfulqa,$PS,RUN=a18_ft_g40k,FOLDS="0 1 2 3 4",EXTRA_OVERRIDES="$TL $ANSG $INIT",STAGES="train eval_val eval_test"
cpu "T5 TruthfulQA tables" "$(summ docs/final_results_a18_truthfulqa.json)" python scripts/final_tables_a18_tqa.py
[ $CHECK_ONLY = 1 ] || tail -12 "$LOG" | sed 's/^/    /' >&2

# ---------------- SciQ (A17, A18)
M17=cache/mistral-7b-instruct__short_a17/sciq
job "S1 A17 answers (8,500; fuzzy)" 300 "import json,sys; g={json.loads(l)['id'] for l in open('$M17/generations.jsonl')}; f=json.load(open('$M17/labels/fuzzy.json')); sys.exit(0 if len(g)==8500 and f['n']==8500 else 1)" \
    -l walltime=10:00:00 -v DATASET=sciq,$PS,STAGES=a16_gen,A16_POOL=a17,A16_BLOCKS="val t5k t7k5_add",LABEL_SETS="fuzzy=fuzzy_match",EXTRA_OVERRIDES="generation.batch_size=64 $OFF"
job "S2 A17 compact features (8,500)" 120 "$(nfeat $M17/features 8500)" \
    -v DATASET=sciq,$PS,STAGES=a16_feats,A16_POOL=a17,A16_BLOCKS="val t5k t7k5_add",A16_MIN_GB=80,EXTRA_OVERRIDES="features.min_free_disk_gb=5 $OFF"
for SZ in 5k 7k5; do
  V=cache/mistral-7b-instruct__short_a17_$SZ/sciq
  job "S3 A17 view $SZ" 60 "$(summ $V/split.json $V/plus/pooled_last.npy)" -v DATASET=sciq,$PS,STAGES=a16_view,A16_POOL=a17,A16_SIZE=$SZ
done
cpu "S5 SciQ zero-shot folder" "$(summ $O/sciq/a18_zs_g40k/seed4/best.pt)" python scripts/a18_zero_shot_runs.py sciq
job "S6 A18a SciQ zero-shot, validation" 60 "$(val5 $O/sciq/a18_zs_g40k/eval/sciq/summary_val.json)" \
    -v DATASET=sciq,$PS,RUN=a18_zs_g40k,EXTRA_OVERRIDES="cache_tag=short_a17_7k5 $A17",STAGES=eval_val
job "S7 extract old SciQ short features (1,000)" 60 "$(nfeat cache/mistral-7b-instruct__short/sciq/features 1000)" \
    -v DATASET=sciq,$PS,STAGES=extract,EXTRA_OVERRIDES="$OFF features.min_free_disk_gb=5"
job "S8 G5k" 300 "$(val5 $O/sciq/a17_g5k/eval/sciq/summary_val.json)" \
    -l walltime=10:00:00 -v DATASET=sciq,$PS,RUN=a17_g5k,EXTRA_OVERRIDES="cache_tag=short_a17_5k $A17",STAGES="train eval_val"
job "S9 SAPLMA5k" 60 "$(summ $O/sciq/a17_baselines5k/plus_probes/summary_val.json)" \
    -v DATASET=sciq,$PS,RUN=a17_baselines5k,EXTRA_OVERRIDES="cache_tag=short_a17_5k $A17",STAGES=probes,PROBE_METHODS=saplma
job "S10 G7k5" 300 "$(val5 $O/sciq/a17_g7k5/eval/sciq/summary_val.json)" \
    -l walltime=12:00:00 -v DATASET=sciq,$PS,RUN=a17_g7k5,EXTRA_OVERRIDES="cache_tag=short_a17_7k5 $A17",STAGES="train eval_val"
job "S11 SAPLMA7k5" 60 "$(summ $O/sciq/a17_baselines7k5/plus_probes/summary_val.json)" \
    -v DATASET=sciq,$PS,RUN=a17_baselines7k5,EXTRA_OVERRIDES="cache_tag=short_a17_7k5 $A17",STAGES=probes,PROBE_METHODS=saplma
job "S12 A18b SciQ FT7k5 (G40k fine-tuned on the 7k5 block)" 300 "$(val5 $O/sciq/a18_ft_g40k_7k5/eval/sciq/summary_val.json)" \
    -l walltime=12:00:00 -v DATASET=sciq,$PS,RUN=a18_ft_g40k_7k5,EXTRA_OVERRIDES="cache_tag=short_a17_7k5 $A17 $INIT",STAGES="train eval_val"
[ $CHECK_ONLY = 1 ] && { log "--check: done (nothing submitted or changed)"; exit 0; }

# ---------------- SciQ decision (rule 1, validation only) and the sealed set, scored once
if [ ! -e docs/final_config_a17.md ]; then
  run python scripts/make_final_config_a17.py
  run python scripts/make_final_config_a17.py --write
fi
grep -qx "UNSEAL sciq_fresh_a17 f75f640dee4e65b6" docs/final_config_a17.md || die "no UNSEAL line in docs/final_config_a17.md"
log "SciQ final configuration: $(python -c "import json;d=json.load(open('docs/final_config_a17.json'));print(d['final'], '| SAPLMA comparator', d['saplma_comparator'])")"
F17=cache/mistral-7b-instruct__short_fresh_a17/sciq
job "S14 fresh_gen fresh_a17 (1,000; full features)" 120 "import json,os,sys; i=json.load(open('$F17/index.json')); sys.exit(0 if i['n']==1000 and i['store_scope']=='all' and os.path.exists('$F17/plus/pooled_last.npy') else 1)" \
    -v DATASET=sciq,$PS,EXTRA_OVERRIDES="cache_tag=short_a17_7k5 $A17 features.store_scope=all features.min_free_disk_gb=5 generation.batch_size=64 $OFF",FRESH_MIN_GB=30,STAGES=fresh_gen
T=$(mktemp /tmp/a17_jobs.XXXXXX)
python - > "$T" <<'EOF' || die "cannot read docs/final_config_a17.json"
import json
d = json.load(open("docs/final_config_a17.json"))
for k, (typ, n, kind, run, ov) in {**d["configs"], **d["refs"]}.items():
    print(f"{k}|{kind}|{run}|{ov}")
EOF
while IFS='|' read -r name kind runname ov <&3; do
  if [ "$kind" = t ]; then
    job "S15 eval_fresh $name" 60 "$(summ $O/sciq/$runname/eval/sciq_fresh_a17/summary.json)" \
        -v DATASET=sciq,$PS,RUN=$runname,EXTRA_OVERRIDES="$ov",STAGES=eval_fresh
  else
    job "S15 fresh_linear $name" 60 "$(summ $O/sciq/$runname/plus_probes/fresh_a17/summary_test.json)" \
        -v DATASET=sciq,$PS,EXTRA_OVERRIDES="$ov",STAGES=fresh_linear,FRESH_SPECS="$runname/plus_probes:saplma"
  fi
done 3< "$T"
cpu "S16 SciQ tables" "$(summ docs/final_results_a17.json)" python scripts/final_tables_a17.py
tail -40 "$LOG" | grep -v "^20" | sed 's/^/    /' >&2
log "ALL DONE: docs/final_results_a18_truthfulqa.json, docs/final_config_a17.md, docs/final_results_a17.json"
