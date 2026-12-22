#!/bin/bash
# A20 waiter (prepared 2026-11-21 by Claude; STARTED BY THE USER). docs/beat_plan.md §19.
# ONE PBS job at a time on the fixed slice (run_experiment.pbs / pbs_gpu_policy.sh); forced CPU offload for every LLM job;
# STOPS AT THE FIRST ERROR; every step is logged to logs/a20_waiter_<start>.log. A step whose result already exists is
# skipped, so after a stop the same command continues with the failed step.
#
#   cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
#   nohup setsid bash scripts/a20_waiter.sh > logs/a20_waiter.nohup 2>&1 < /dev/null &
#   bash scripts/a20_waiter.sh --check      # preconditions, selftests and the step list only; submits and changes nothing
#
# Order (B first, then V2, then V1; fresh_a20 is touched only after the Rule 1 declaration):
#   C0 seal fresh_a20 + A20 pool (ids only)       C1 A17 answer/label hashes BEFORE      C2 B view (CPU)
#   J1 B: train (G40k init) + eval_val
#   J2 V2 samples (3 per training question)       J3 V2 sample features (compact)        C3 V2 view (CPU)
#   J4 V2: train (G40k init) + eval_val
#   C4 V1 view (CPU)                              J5 V1 FULL features (7,500)            J6 V1: train (G40k init) + eval_val
#   C5 Rule 1 -> docs/final_config_a20.md/.json (UNSEAL line; validation only; HARD RULE audit of every scored config)
#   J7 fresh_a20 cache: opens the seal, copies the A17 master rows, FULL features, pooled states
#   C6 A17 hashes unchanged + fresh_a20 rows = master rows
#   J8 each configuration scored ONCE: B V2 V1 G5k ZS R0.7k SCE0.7k PROP0.7k (eval_fresh), SP5k (fresh_linear)
#   C7 hashes AFTER                               C8 tables -> docs/final_results_a20.md/.json
# CLOSED: fresh_a17 and the first SciQ sealed set. No step names them; the waiter stops if either set's access-log line
# count changes. HARD RULE: the scoring code itself refuses any model that trained on a fresh_a20 question (src.plus.a20).
set -u -o pipefail
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
cd "$PROJ" || exit 1
CHECK_ONLY=0; [ "${1:-}" = "--check" ] && CHECK_ONLY=1
mkdir -p logs
LOG="logs/a20_waiter_$(date +%Y%m%d_%H%M%S).log"
O="outputs/mistral-7b-instruct"
PS=EXP=plus_short
OFF="llm.offload_gpu_gib=8 llm.offload_skip_if_free_gib=1000"
ANS="graph.token_scope=answer features.store_scope=answer"
FS="dataset.fresh_set=fresh_a20"
INIT="train.init_from=outputs/mistral-7b-instruct/triviaqa/a16_g40k/seed{seed}/best.pt"
B_OV="cache_tag=short_a20_6k5 $ANS $FS"
V2_OV="cache_tag=short_a20_6k5v2 $ANS $FS"
V1_OV="cache_tag=short_a20_6k5full graph.token_scope=all $FS"
M17=cache/mistral-7b-instruct__short_a17/sciq
VB=cache/mistral-7b-instruct__short_a20_6k5/sciq
VS=cache/mistral-7b-instruct__short_a20_v2s/sciq
VV2=cache/mistral-7b-instruct__short_a20_6k5v2/sciq
VV1=cache/mistral-7b-instruct__short_a20_6k5full/sciq
F20=cache/mistral-7b-instruct__short_fresh_a20/sciq
ACC=docs/fresh_test_ids/access_log.jsonl
VIEW="python -m src.plus.a20 view --dataset sciq --config configs/experiments/plus_short.yaml --kind"

log() { echo "$(date '+%F %T') $*" | tee -a "$LOG" >&2; }
die() { log "STOPPED: $*"; log "nothing after this step was run; fix the cause and start the waiter again (finished steps are skipped)"; exit 1; }
run() { log "RUN: $*"; "$@" >> "$LOG" 2>&1; local rc=$?; [ $rc -eq 0 ] || die "exit $rc from: $*"; }
py() { python -c "$1" >> "$LOG" 2>&1; }            # a check: exit 0 = holds

exec 9> "$PROJ/logs/.a20_waiter.lock"
flock -n 9 || { echo "another a20_waiter is running" >&2; exit 1; }
source /apps/compilers/anaconda3/etc/profile.d/conda.sh && conda activate tracklgd || die "conda activate tracklgd failed"
export HF_HOME="$PROJ/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONPATH="$PROJ"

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
# access-log line counts of the CLOSED sets (fresh_a17; the first SciQ set = dataset sciq without fresh_set) and of fresh_a20
acc_count() { python -c "
import json,sys
n={'a17':0,'first':0,'a20':0}
for l in open('$ACC'):
    if l.strip():
        a=json.loads(l); f=a.get('fresh_set')
        if f=='fresh_a17': n['a17']+=1
        elif f=='fresh_a20': n['a20']+=1
        elif a.get('dataset')=='sciq' and f is None: n['first']+=1
print(n['$1'])"; }
closed_unchanged() {
  [ "$(acc_count a17)" = "$N17" ] || die "the access log gained a fresh_a17 line: fresh_a17 is CLOSED"
  [ "$(acc_count first)" = "$N1" ] || die "the access log gained a first-SciQ-sealed-set line: that set is CLOSED"
  [ -e docs/a20_a17_hashes_before.json ] && { python scripts/a20_hashes.py check >> "$LOG" 2>&1 || die "the A17 answers/labels changed (scripts/a20_hashes.py check)"; }
  return 0
}
free_gb() { df -BG --output=avail "$PROJ" | tail -1 | tr -dc 0-9; }
# job <name> <poll s> <min free GB> <check python> <qsub args...>: skip if the check holds; else submit, wait, re-check
job() {
  local name="$1" poll="$2" mingb="$3" chk="$4"; shift 4
  if py "$chk"; then log "$name: already done, skipped"; return 0; fi
  if [ "$mingb" -gt 0 ]; then
    local fr; fr=$(free_gb)
    if [ "$fr" -lt "$mingb" ]; then
      [ $CHECK_ONLY = 1 ] && { log "$name: would STOP now: ${fr} GB free < ${mingb} GB needed"; return 0; }
      die "$name needs ${mingb} GB free on /Data4 (has ${fr} GB); nothing submitted"
    fi
    log "$name: disk ok (${fr} GB free >= ${mingb} GB)"
  fi
  [ $CHECK_ONLY = 1 ] && { log "$name: would be submitted"; return 0; }
  local mine; mine=$(qselect -u "$USER" -s QRHE 2>/dev/null | wc -l)
  [ "$mine" = 0 ] || die "$mine other PBS job(s) of $USER are queued/running: one job at a time"
  local id; id=$(qsub "$@" run_experiment.pbs) || die "qsub failed for $name"
  log "submitted $name: $id"
  wait_job "$id" "$name" "$poll"
  py "$chk" || die "$name finished with exit 0 but its result check fails"
  closed_unchanged
  log "$name: done"
}
cpu() {   # cpu <name> <check python> <command...>
  local name="$1" chk="$2"; shift 2
  if py "$chk"; then log "$name: already done, skipped"; return 0; fi
  [ $CHECK_ONLY = 1 ] && { log "$name: would run (CPU)"; return 0; }
  run "$@"; py "$chk" || die "$name ran but its result check fails"; closed_unchanged; log "$name: done"
}
summ() { echo "import pathlib,sys; sys.exit(0 if all(pathlib.Path(p).exists() for p in '$*'.split()) else 1)"; }
nfeat() { echo "import json,pathlib,sys; d=pathlib.Path('$1'); n=sum(1 for _ in (d/'features').glob('*.pt')); i=json.load(open(d/'index.json')) if (d/'index.json').exists() else {}; sys.exit(0 if n == $2 and i.get('n') == $2 and i.get('store_scope') == '$3' else 1)"; }
val5() { echo "import json,math,sys; v=json.load(open('$1'))['val_auroc']['values']; sys.exit(0 if len(v)==5 and all(map(math.isfinite,v)) else 1)"; }

log "A20 waiter started (pid $$); log $LOG$([ $CHECK_ONLY = 1 ] && echo ' (--check: nothing is submitted or changed)')"
# ---------------- preconditions
N17=$(acc_count a17); N1=$(acc_count first)
log "access log: fresh_a17 lines $N17, first-SciQ-set lines $N1 (both CLOSED: must not change); fresh_a20 lines $(acc_count a20)"
for s in 0 1 2 3 4; do [ -s "$O/triviaqa/a16_g40k/seed$s/best.pt" ] || die "G40k seed $s checkpoint missing"; done
for f in data/plus/sciq_a17_ids.json $M17/generations.jsonl $M17/index.json $M17/labels/fuzzy.json \
         data/processed/sciq__short_a17/questions.jsonl cache/mistral-7b-instruct__short_a17_5k/sciq/split.json \
         $O/sciq/a17_g5k/eval/sciq/summary_val.json $O/sciq/a17_baselines5k/plus_probes/models.pt \
         $O/sciq/a18_zs_g40k/a18_zero_shot.json $O/sciq/plus_short_ref/eval/sciq/summary_val.json \
         $O/sciq/plus_short_sce/eval/sciq/summary_val.json $O/sciq/plus_short_sce_nsrfam/eval/sciq/summary_val.json; do
  [ -s "$f" ] || die "missing input $f"
done
patch -p1 -R --dry-run -s < patches/a16_after_W/01_eval_without_train_features.diff > /dev/null 2>&1 || die "patch 01 is not applied"
if [ -e docs/final_config_a20.json ]; then log "A20 declaration exists (written $(python -c "import json;print(json.load(open('docs/final_config_a20.json'))['written'])"))"
else
  [ "$(acc_count a20)" = 0 ] || die "the access log has a fresh_a20 line without docs/final_config_a20.json"
  [ -e "$F20" ] && die "a fresh_a20 cache exists without docs/final_config_a20.json"
  ls -d $O/sciq/*/eval/sciq_fresh_a20 $O/sciq/*/plus_probes/fresh_a20 > /dev/null 2>&1 && die "something was scored on fresh_a20 without the declaration"
fi
log "disk: $(free_gb) GB free (plan: ~82 GB V2 sample features, ~113 GB V1 full features, ~15 GB fresh_a20; gates before J3, J5, J7)"
run python scripts/make_final_config_a20.py --selftest
[ -e docs/fresh_test_ids/sciq_fresh_a20.json ] && run python scripts/make_sciq_a20_pools.py --check

# ---------------- C0, C1: seal (ids only) and the A17 hashes
cpu "C0 seal fresh_a20 (1,000 of t7k5_add, seed 2060) + A20 pool" "$(summ docs/fresh_test_ids/sciq_fresh_a20.json data/plus/sciq_a20_ids.json)" \
    python scripts/make_sciq_a20_pools.py
cpu "C1 A17 answer/label hashes BEFORE" "$(summ docs/a20_a17_hashes_before.json)" python scripts/a20_hashes.py before

# ---------------- B
cpu "C2 B view short_a20_6k5 (6,500 + 1,000)" "$(summ $VB/split.json)" $VIEW b
job "J1 B: FT7k5 recipe on 6.5k (G40k init), train + eval_val" 300 0 "$(val5 $O/sciq/a20_b/eval/sciq/summary_val.json)" \
    -l walltime=10:00:00 -v DATASET=sciq,$PS,RUN=a20_b,STAGES="train eval_val",EXTRA_OVERRIDES="$B_OV $INIT"
[ $CHECK_ONLY = 1 ] || log "B validation: $(python -c "import json;v=json.load(open('$O/sciq/a20_b/eval/sciq/summary_val.json'))['val_auroc'];print(round(v['mean'],4),'+-',round(v['std'],4))")"

# ---------------- V2
job "J2 V2 samples: 3 per training question (19,500; T 0.6, top-k 50, top-p 0.9; fuzzy)" 300 0 \
    "import json,sys; d=json.load(open('$VS/split.json')); sys.exit(0 if len(d['train'])==19500 else 1)" \
    -l walltime=10:00:00 -v DATASET=sciq,$PS,STAGES=a20_v2_gen,EXTRA_OVERRIDES="generation.batch_size=64 $OFF"
job "J3 V2 sample features (19,500, compact)" 120 112 "$(nfeat $VS 19500 answer)" \
    -l walltime=06:00:00 -v DATASET=sciq,$PS,STAGES=extract,EXTRA_OVERRIDES="cache_tag=short_a20_v2s features.store_scope=answer features.min_free_disk_gb=5 $OFF"
cpu "C3 V2 view short_a20_6k5v2 (6,500 + 19,500 samples; val 1,000)" "$(summ $VV2/split.json)" $VIEW v2
job "J4 V2: B + 3 samples per training question (G40k init), train + eval_val" 300 0 "$(val5 $O/sciq/a20_v2/eval/sciq/summary_val.json)" \
    -l walltime=12:00:00 -v DATASET=sciq,$PS,RUN=a20_v2,STAGES="train eval_val",EXTRA_OVERRIDES="$V2_OV $INIT"

# ---------------- V1
cpu "C4 V1 view short_a20_6k5full (answers only)" "$(summ $VV1/split.json)" $VIEW v1
job "J5 V1 FULL features (7,500)" 120 158 "$(nfeat $VV1 7500 all)" \
    -l walltime=06:00:00 -v DATASET=sciq,$PS,STAGES=extract,EXTRA_OVERRIDES="cache_tag=short_a20_6k5full features.store_scope=all features.min_free_disk_gb=5 $OFF"
job "J6 V1: B with the full graph (G40k init), train + eval_val" 300 0 "$(val5 $O/sciq/a20_v1/eval/sciq/summary_val.json)" \
    -l walltime=12:00:00 -v DATASET=sciq,$PS,RUN=a20_v1,STAGES="train eval_val",EXTRA_OVERRIDES="$V1_OV $INIT"
if [ $CHECK_ONLY = 1 ]; then
  log "C5 Rule 1 declaration: would run (CPU) once B, V2 and V1 have validation results"
  log "J7 fresh_a20 cache (seal, master rows, full features, pooled): would be submitted after C5 (needs 35 GB free)"
  log "C6 hashes check; J8 nine scoring jobs (B V2 V1 G5k ZS R0.7k SCE0.7k PROP0.7k, SP5k), each once; C7 hashes after; C8 tables: would follow"
  log "--check: done (nothing submitted or changed)"; exit 0
fi

# ---------------- decision (validation only) and the sealed set
cpu "C5 Rule 1 -> docs/final_config_a20.md (UNSEAL)" "$(summ docs/final_config_a20.md docs/final_config_a20.json)" \
    python scripts/make_final_config_a20.py --write
SHA16=$(python -c "import json;print(json.load(open('docs/fresh_test_ids/sciq_fresh_a20.json'))['ids_sha256'][:16])")
grep -qx "UNSEAL sciq_fresh_a20 $SHA16" docs/final_config_a20.md || die "no UNSEAL line in docs/final_config_a20.md"
log "A20 final configuration (Rule 1): $(python -c "import json;d=json.load(open('docs/final_config_a20.json'));print(d['final'],'|',d['rule1']['why'])")"
job "J7 fresh_a20 cache (seal; A17 master rows; FULL features; pooled)" 120 0 \
    "import json,os,sys; i=json.load(open('$F20/index.json')); sys.exit(0 if i['n']==1000 and i['store_scope']=='all' and os.path.exists('$F20/plus/pooled_last.npy') and os.path.exists('$F20/a20_fresh.json') else 1)" \
    -v DATASET=sciq,$PS,STAGES=a20_fresh,FRESH_MIN_GB=35,EXTRA_OVERRIDES="cache_tag=short_a20_6k5 $FS features.min_free_disk_gb=5 $OFF"
cpu "C6 hashes: A17 unchanged and fresh_a20 rows = master rows" \
    "import json,sys; d=json.load(open('docs/a20_a17_hashes_after.json')) if __import__('os').path.exists('docs/a20_a17_hashes_after.json') else {}; sys.exit(0 if d.get('ok') else 1)" \
    python scripts/a20_hashes.py after
T=$(mktemp /tmp/a20_jobs.XXXXXX)
python - > "$T" <<'EOF' || die "cannot read docs/final_config_a20.json"
import json
d = json.load(open("docs/final_config_a20.json"))
for k, (typ, kind, run, ov) in {**d["configs"], **d["refs"]}.items():
    print(f"{k}|{kind}|{run}|{ov}")
EOF
while IFS='|' read -r name kind runname ov <&3; do
  if [ "$kind" = t ]; then
    job "J8 eval_fresh $name" 60 0 "$(summ $O/sciq/$runname/eval/sciq_fresh_a20/summary.json)" \
        -v DATASET=sciq,$PS,RUN=$runname,EXTRA_OVERRIDES="$ov",STAGES=eval_fresh
  else
    job "J8 fresh_linear $name" 60 0 "$(summ $O/sciq/$runname/plus_probes/fresh_a20/summary_test.json)" \
        -v DATASET=sciq,$PS,EXTRA_OVERRIDES="$ov",STAGES=fresh_linear,FRESH_SPECS="$runname/plus_probes:saplma"
  fi
done 3< "$T"
rm -f "$T"
run python scripts/a20_hashes.py after
log "C7 hashes after: $(python -c "import json;d=json.load(open('docs/a20_a17_hashes_after.json'));print('ok' if d['ok'] else 'NOT OK', d['differences'], d['fresh_a20_vs_master'])")"
python -c "import json,sys; sys.exit(0 if json.load(open('docs/a20_a17_hashes_after.json'))['ok'] else 1)" || die "hashes after: differences"
cpu "C8 A20 tables" "$(summ docs/final_results_a20.json docs/final_results_a20.md)" python scripts/final_tables_a20.py
closed_unchanged
tail -60 "$LOG" | grep -v "^20" | sed 's/^/    /' >&2
log "ALL DONE: docs/final_config_a20.md, docs/final_results_a20.md, docs/a20_a17_hashes_{before,after}.json"
