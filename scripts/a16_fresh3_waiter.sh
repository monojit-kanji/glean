#!/bin/bash
# A16g waiter (prepared 2026-11-19 by Claude; STARTED BY THE USER). Runs the fresh3 step unattended, in order, one PBS job
# at a time, and STOPS AT THE FIRST ERROR. Every step is logged to logs/a16_fresh3_waiter_<start>.log.
#
#   cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
#   nohup setsid bash scripts/a16_fresh3_waiter.sh 44050 44051 > logs/a16_fresh3_waiter.nohup 2>&1 < /dev/null &
#   (dry check of everything that can be checked now, submits nothing:  bash scripts/a16_fresh3_waiter.sh 44050 44051 --check)
#
# Steps (beat_plan.md §16 A16g):
#  1. wait until R1 (G40k, train eval_val) and R2 (SAPLMA40k) are finished, BOTH with Exit_status 0 (qstat -x);
#  2. require both 40k validation summaries (G40k: 5 finite seed values; SAPLMA40k);
#  3. apply patch 01 (skipped if already applied), then CPU tests: test_a16f_empty_answer, test_a16_pipeline --real 20;
#  4. make_final_config_a16.py preview, then --write with --excluded G20k (writes the UNSEAL line: fresh3 opens);
#  5. fresh_gen (forced offload, batch 64): require 1,000 fresh3 features + pooled_last;
#  6. every scoring job listed in docs/final_config_a16.json (eval_fresh / fresh_linear; G20k is not in it), one by one,
#     each requiring exit 0 and its summary file;
#  7. scripts/final_tables_a16.py -> docs/final_results_a16.json (tables in this log);
#  8. G20k (train eval_val, validation only, A16g), waited for and its validation AUROC logged.
set -u -o pipefail
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
cd "$PROJ" || exit 1
R1="${1:?usage: a16_fresh3_waiter.sh <R1 job id (G40k)> <R2 job id (SAPLMA40k)> [--check]}"
R2="${2:?usage: a16_fresh3_waiter.sh <R1 job id (G40k)> <R2 job id (SAPLMA40k)> [--check]}"
CHECK_ONLY=0; [ "${3:-}" = "--check" ] && CHECK_ONLY=1
mkdir -p logs
LOG="logs/a16_fresh3_waiter_$(date +%Y%m%d_%H%M%S).log"
O="outputs/mistral-7b-instruct/triviaqa"
F3="cache/mistral-7b-instruct__short_fresh3/triviaqa"
PS=EXP=plus_short
OFF="llm.offload_gpu_gib=8 llm.offload_skip_if_free_gib=1000"
A16="graph.token_scope=answer features.store_scope=answer nsr.anchor_setup=short dataset.fresh_set=fresh3"
A16_20K="cache_tag=short_a16_20k $A16"
EXCL=(--excluded G20k --reason "A16g: time; trained afterwards for validation only")

log() { echo "$(date '+%F %T') $*" | tee -a "$LOG" >&2; }   # stderr: never captured by $(...)
die() { log "STOPPED: $*"; log "nothing after this step was run"; exit 1; }
run() { log "RUN: $*"; "$@" >> "$LOG" 2>&1; local rc=$?; [ $rc -eq 0 ] || die "exit $rc from: $*"; }

exec 9> "$PROJ/logs/.a16_fresh3_waiter.lock"
flock -n 9 || { echo "another a16_fresh3_waiter is running" >&2; exit 1; }
source /apps/compilers/anaconda3/etc/profile.d/conda.sh && conda activate tracklgd || die "conda activate tracklgd failed"
export HF_HOME="$PROJ/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2

qattr() { qstat -x -f "$1" 2>/dev/null | awk -F' = ' -v k="$2" '$1 ~ "^ *"k"$" {print $2}'; }
wait_job() {   # wait_job <id> <name> <poll s>: returns when finished with exit 0, else stops the waiter
  local id="$1" name="$2" poll="$3" st fails=0
  log "waiting for $name ($id)"
  while :; do
    st=$(qattr "$id" job_state)
    if [ -z "$st" ]; then
      fails=$((fails + 1)); [ $fails -ge 20 ] && die "qstat cannot see $name ($id) (20 tries)"
    else
      fails=0; [ "$st" = F ] && break
    fi
    sleep "$poll"
  done
  local es; es=$(qattr "$id" Exit_status)
  log "$name ($id) finished: Exit_status ${es:-none}"
  [ "${es:-x}" = 0 ] || die "$name ($id) did not exit 0 (see logs/*_${id%%.*}.master.out and .err)"
}
submit() {     # submit <name> <qsub args...>: one job, no dependency (the previous one has finished)
  local name="$1"; shift; local id
  id=$(qsub "$@" run_experiment.pbs) || die "qsub failed for $name"
  log "submitted $name: $id"; echo "$id"
}

log "A16g fresh3 waiter started (pid $$); R1=$R1 (G40k) R2=$R2 (SAPLMA40k); log $LOG"
# 0. fail fast on things that must hold now
[ -e docs/final_config_a16.md ] && die "docs/final_config_a16.md already exists (fresh3 already unsealed?)"
[ -e "$F3" ] && die "$F3 already exists"
grep -q '"fresh_set": "fresh3"' docs/fresh_test_ids/access_log.jsonl && die "the access log already has a fresh3 line"
[ -e "$O/a16_g20k" ] && die "$O/a16_g20k exists; A16g trains G20k only after the fresh3 scoring"
for i in "$R1" "$R2"; do [ -n "$(qattr "$i" job_state)" ] || die "qstat -x does not know job $i"; done
run python scripts/make_final_config_a16.py --selftest
if [ $CHECK_ONLY = 1 ]; then
  log "--check: preconditions hold; R1 $(qattr "$R1" job_state), R2 $(qattr "$R2" job_state); nothing submitted or changed"
  exit 0
fi

# 1-2. R1 and R2 finished with exit 0, and both 40k validation summaries exist
wait_job "$R1" "R1 G40k" 300
wait_job "$R2" "R2 SAPLMA40k" 120
run python - <<'EOF'
import json, math
O = "outputs/mistral-7b-instruct/triviaqa"
g = json.load(open(f"{O}/a16_g40k/eval/triviaqa/summary_val.json"))["val_auroc"]
assert len(g["values"]) == 5 and all(math.isfinite(v) for v in g["values"]), g
s = json.load(open(f"{O}/a16_baselines40k/plus_probes/summary_val.json"))["methods"]["saplma"]["val_auroc"]
assert math.isfinite(s["mean"]), s
print(f"G40k val AUROC {g['mean']:.4f} ± {g['std']:.4f} (5 seeds); SAPLMA40k {s['mean']:.4f} ± {s['std']:.4f}")
EOF
tail -1 "$LOG" | sed 's/^/    /' >&2

# 3. patch 01 + CPU tests
if patch -p1 -R --dry-run -s < patches/a16_after_W/01_eval_without_train_features.diff > /dev/null 2>&1; then
  log "patch 01 already applied; skipped"
else
  run patch -p1 --dry-run < patches/a16_after_W/01_eval_without_train_features.diff
  run patch -p1 < patches/a16_after_W/01_eval_without_train_features.diff
fi
T=$(mktemp -d /tmp/a16g_tests.XXXXXX)
run env CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python scripts/test_a16f_empty_answer.py "$T/a16f"
run env CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python scripts/test_a16_pipeline.py "$T/a16" --real 20
grep -q "^0 failure(s)" <(tail -3 "$LOG") || die "test_a16_pipeline reported failures"

# 4. rule 1 on validation -> final_config_a16.md with the UNSEAL line
run python scripts/make_final_config_a16.py "${EXCL[@]}"
run python scripts/make_final_config_a16.py "${EXCL[@]}" --write
grep -qx "UNSEAL triviaqa_fresh3 0c3d5b03cad1d7c3" docs/final_config_a16.md || die "no UNSEAL line in docs/final_config_a16.md"
log "final configuration: $(python -c "import json;d=json.load(open('docs/final_config_a16.json'));print(d['final'], '| SAPLMA comparator', d['saplma_comparator'], '| excluded', d['excluded_from_rule1_and_fresh3'])")"

# 5. fresh3 answers + compact features + pooled states
J=$(submit fresh_gen -v DATASET=triviaqa,$PS,EXTRA_OVERRIDES="cache_tag=short_a16_10k $A16 features.min_free_disk_gb=5 generation.batch_size=64 $OFF",FRESH_MIN_GB=15,STAGES=fresh_gen) || exit 1
wait_job "$J" fresh_gen 120
run python - <<'EOF'
import json, os
d = "cache/mistral-7b-instruct__short_fresh3/triviaqa"
idx = json.load(open(f"{d}/index.json")); gens = [json.loads(l) for l in open(f"{d}/generations.jsonl") if l.strip()]
assert idx["n"] == 1000 and len(gens) == 1000 and idx["store_scope"] == "answer", (idx["n"], len(gens), idx.get("store_scope"))
assert os.path.exists(f"{d}/plus/pooled_last.npy")
print(f"fresh3: 1000 answers, {sum(g['label'] for g in gens)} hallucinations, {sum(not g['answer'].strip() for g in gens)} empty answers; "
      "1000 compact feature files; pooled_last present")
EOF
tail -1 "$LOG" | sed 's/^/    /' >&2

# 6. score every configuration of final_config_a16.json once (G20k is not in it)
python - > "$T/jobs.txt" <<'EOF' || die "cannot read docs/final_config_a16.json"
import json
d = json.load(open("docs/final_config_a16.json"))
assert "G20k" not in d["configs"]
for k, (typ, n, kind, run, ov) in d["configs"].items():
    print(f"{k}|{kind}|{run}|{ov}")
EOF
log "scoring jobs: $(cut -d'|' -f1 "$T/jobs.txt" | tr '\n' ' ')"
while IFS='|' read -r name kind runname ov <&3; do
  if [ "$kind" = t ]; then
    J=$(submit "eval_fresh $name" -v DATASET=triviaqa,$PS,RUN=$runname,EXTRA_OVERRIDES="$ov",STAGES=eval_fresh) || exit 1
    wait_job "$J" "eval_fresh $name" 60
    out="$O/$runname/eval/triviaqa_fresh3/summary.json"
  else
    J=$(submit "fresh_linear $name" -v DATASET=triviaqa,$PS,EXTRA_OVERRIDES="$ov",STAGES=fresh_linear,FRESH_SPECS="$runname/plus_probes:saplma") || exit 1
    wait_job "$J" "fresh_linear $name" 60
    out="$O/$runname/plus_probes/fresh3/summary_test.json"
  fi
  [ -s "$out" ] || die "$name: $out missing after exit 0"
  log "$name scored: $out"
done 3< "$T/jobs.txt"

# 7. tables, claims, A16b
run python scripts/final_tables_a16.py docs/final_results_a16.json
log "fresh3 results: docs/final_results_a16.json (tables above in this log)"

# 8. G20k for the validation scaling curve only (A16g)
J=$(submit "G20k (validation only, A16g)" -l walltime=08:00:00 -v DATASET=triviaqa,$PS,RUN=a16_g20k,EXTRA_OVERRIDES="$A16_20K",STAGES="train eval_val") || exit 1
wait_job "$J" "G20k" 300
run python -c "import json;v=json.load(open('$O/a16_g20k/eval/triviaqa/summary_val.json'))['val_auroc'];print(f\"G20k val AUROC {v['mean']:.4f} ± {v['std']:.4f} (validation only; never scored on fresh3)\")"
tail -1 "$LOG" | sed 's/^/    /' >&2
log "ALL DONE"
