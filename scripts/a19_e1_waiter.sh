#!/bin/bash
# A19 / E1 waiter (prepared 2026-11-20 by Claude; STARTED BY THE USER). beat_plan.md §18, §18.1, §18.2.
# ONE PBS job at a time on the fixed slice (run_experiment.pbs / pbs_gpu_policy.sh); STOPS AT THE FIRST ERROR; every step is
# logged to logs/a19_e1_waiter_<start>.log. A step whose result already exists is skipped, so after a stop the same command
# continues with the failed step.
#
#   cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
#   nohup setsid bash scripts/a19_e1_waiter.sh > logs/a19_e1_waiter.nohup 2>&1 < /dev/null &
#   bash scripts/a19_e1_waiter.sh --check      # preconditions + selftests only; submits and changes nothing
#
# Order (E1 first: cheap, validation only; the first sealed set is touched only after the A19 declaration is written):
#   J1  E1 labels match_or_rouge / rouge_diff / bleurt on the A17 master cache (8,500 dev answers; GPU for BLEURT)
#   C1  E1 report -> docs/label_sensitivity_sciq.md (CPU)
#   J2  A19 consistency samples + features for the 1,000 A17 validation answers (13 Nov settings; batch_questions 6; offload)
#   C2  A19 declaration -> docs/final_config_a19.md/.json (CPU; validation only; refuses after any fresh-set step)
#   C3  hashes of the first sealed set's cache BEFORE re-extraction (CPU)
#   J3  re-extract its features (1,000, full scope; offload)
#   C4  hashes AFTER: must be identical (answers, labels, ids, split, questions, samples, consistency, pooled states)
#   J4  FT7k5 scored ONCE on the first sealed set (eval_fresh, dataset.fresh_set=fresh)
#   C5  A19 tables -> docs/final_results_a19.md/.json (CPU)
# fresh_a17 is CLOSED: no step names it; the waiter stops if its access-log line count changes.
set -u -o pipefail
PROJ="/Data4/da_25201811/M.Tech Project/TrackLGD"
cd "$PROJ" || exit 1
CHECK_ONLY=0; [ "${1:-}" = "--check" ] && CHECK_ONLY=1
mkdir -p logs
LOG="logs/a19_e1_waiter_$(date +%Y%m%d_%H%M%S).log"
O="outputs/mistral-7b-instruct"
PS=EXP=plus_short
OFF="llm.offload_gpu_gib=8 llm.offload_skip_if_free_gib=1000"
M17OV="cache_tag=short_a17 dataset.pool=a17 dataset.split.mode=all_train dataset.split.reuse_default_split=false protocol=null"
FT_OV="cache_tag=short_a17_7k5 graph.token_scope=answer features.store_scope=answer dataset.fresh_set=fresh"
FRESHOV="cache_tag=short_fresh dataset.pool=fresh dataset.split.mode=all_test dataset.split.reuse_default_split=false protocol=null"
M17=cache/mistral-7b-instruct__short_a17/sciq
V7=cache/mistral-7b-instruct__short_a17_7k5/sciq
F1=cache/mistral-7b-instruct__short_fresh/sciq
ACC=docs/fresh_test_ids/access_log.jsonl

log() { echo "$(date '+%F %T') $*" | tee -a "$LOG" >&2; }
die() { log "STOPPED: $*"; log "nothing after this step was run; fix the cause and start the waiter again (finished steps are skipped)"; exit 1; }
run() { log "RUN: $*"; "$@" >> "$LOG" 2>&1; local rc=$?; [ $rc -eq 0 ] || die "exit $rc from: $*"; }
py() { python -c "$1" >> "$LOG" 2>&1; }            # a check: exit 0 = holds

exec 9> "$PROJ/logs/.a19_e1_waiter.lock"
flock -n 9 || { echo "another a19_e1_waiter is running" >&2; exit 1; }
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
  [ "${es:-x}" = 0 ] || die "$name ($id) did not exit 0 (see logs/*_${id%%.*}.out and .err)"
}
a17_unchanged() { [ "$(grep -c '"fresh_a17"' "$ACC")" = "$N17" ] || die "the access log gained a fresh_a17 line: fresh_a17 is CLOSED"; }
# job <name> <poll s> <check python> <qsub args...>: skip if the check holds; else submit, wait (exit 0), re-check
job() {
  local name="$1" poll="$2" chk="$3"; shift 3
  if py "$chk"; then log "$name: already done, skipped"; return 0; fi
  [ $CHECK_ONLY = 1 ] && { log "$name: would be submitted"; return 0; }
  local mine; mine=$(qselect -u "$USER" -s QRHE 2>/dev/null | wc -l)
  [ "$mine" = 0 ] || die "$mine other PBS job(s) of $USER are queued/running: one job at a time"
  local id; id=$(qsub "$@" run_experiment.pbs) || die "qsub failed for $name"
  log "submitted $name: $id"
  wait_job "$id" "$name" "$poll"
  py "$chk" || die "$name finished with exit 0 but its result check fails"
  a17_unchanged
  log "$name: done"
}
cpu() {   # cpu <name> <check python> <command...>
  local name="$1" chk="$2"; shift 2
  if py "$chk"; then log "$name: already done, skipped"; return 0; fi
  [ $CHECK_ONLY = 1 ] && { log "$name: would run (CPU)"; return 0; }
  run "$@"; py "$chk" || die "$name ran but its result check fails"; a17_unchanged; log "$name: done"
}
summ() { echo "import pathlib,sys; sys.exit(0 if all(pathlib.Path(p).exists() for p in '$*'.split()) else 1)"; }
nfeat() { echo "import pathlib,sys; n=sum(1 for _ in pathlib.Path('$1').glob('*.pt')); sys.exit(0 if n == $2 else 1)"; }

log "A19/E1 waiter started (pid $$); log $LOG$([ $CHECK_ONLY = 1 ] && echo ' (--check: nothing is submitted or changed)')"
# ---------------- preconditions
N17=$(grep -c '"fresh_a17"' "$ACC"); log "fresh_a17 access-log lines at start: $N17 (must not change)"
grep -qx "UNSEAL sciq 175162f759cdb317" docs/final_config_plus.md || die "the first SciQ sealed set's UNSEAL line is missing"
for f in $O/sciq/a18_ft_g40k_7k5/eval/sciq/val_predictions.csv $O/sciq/a17_g7k5/eval/sciq/val_predictions.csv \
         $O/sciq/a17_baselines7k5/plus_probes/val_predictions.csv $F1/plus/consistency.json $F1/generations.jsonl \
         $M17/generations.jsonl $V7/split.json docs/manual_labels/sciq_short_fresh_50_s3202__user.json; do
  [ -s "$f" ] || die "missing input $f"
done
for s in 0 1 2 3 4; do [ -s "$O/sciq/a18_ft_g40k_7k5/seed$s/best.pt" ] || die "FT7k5 seed $s checkpoint missing"; done
[ -d hf_cache ] && ls -d hf_cache/hub/models--lucadiliello--BLEURT-20* > /dev/null 2>&1 || die "BLEURT-20 checkpoint not in hf_cache"
patch -p1 -R --dry-run -s < patches/a16_after_W/01_eval_without_train_features.diff > /dev/null 2>&1 || die "patch 01 is not applied"
if [ -e docs/final_config_a19.json ]; then log "A19 declaration exists (written $(python -c "import json;print(json.load(open('docs/final_config_a19.json'))['written'])"))"
else [ -e $O/sciq/a18_ft_g40k_7k5/eval/sciq_fresh ] && die "FT7k5 was scored on the first sealed set without docs/final_config_a19.json"; fi
log "disk: $(df -BG /Data4 | tail -1 | awk '{print $4}') free (plan: about 16 GB)"
run python scripts/make_final_config_a19.py --selftest
run python scripts/final_tables_a19.py --selftest-13nov

# ---------------- E1 (validation only)
job "J1 E1 labels match_or_rouge / rouge_diff / bleurt (A17 master, 8,500 dev answers)" 60 \
    "import json,sys; ok=all((lambda d: d['n']==8500 and d['method']==m)(json.load(open('$M17/labels/'+m+'.json'))) for m in ('match_or_rouge','rouge_diff','bleurt')); sys.exit(0 if ok else 1)" \
    -v DATASET=sciq,$PS,STAGES=relabel_sets,LABEL_SETS="match_or_rouge=match_or_rouge rouge_diff=rouge_diff bleurt=bleurt",LABEL_IDS=all,EXTRA_OVERRIDES="$M17OV"
cpu "C1 E1 report" "$(summ docs/label_sensitivity_sciq.md docs/label_sensitivity_sciq.json)" python scripts/e1_label_sensitivity.py

# ---------------- A19 validation inputs and declaration
job "J2 A19 consistency samples, A17 validation (1,000 x 10)" 300 \
    "import json,sys; d=json.load(open('$V7/plus/consistency.json')); sys.exit(0 if d['n']==1000 and d.get('ids_scope')=='val' else 1)" \
    -l walltime=08:00:00 -v DATASET=sciq,$PS,STAGES=sample,EXTRA_OVERRIDES="cache_tag=short_a17_7k5 graph.token_scope=answer features.store_scope=answer sampling.dev_split=val sampling.batch_questions=6 $OFF"
[ $CHECK_ONLY = 1 ] && { log "--check: done (nothing submitted or changed)"; exit 0; }
cpu "C2 A19 declaration (validation only)" "$(summ docs/final_config_a19.md docs/final_config_a19.json)" \
    python scripts/make_final_config_a19.py --write
log "A19 validation: $(python -c "import json;d=json.load(open('docs/final_config_a19.json'));print({k:round(v['val_auroc_in_sample']['mean'],4) for k,v in d['validation'].items()})")"

# ---------------- the first sealed set: proof of unchanged answers/labels/ids around the re-extraction, then scoring once
cpu "C3 hashes before re-extraction" "$(summ docs/a19_fresh_hashes_before.json)" python scripts/a19_fresh_hashes.py before
job "J3 re-extract first sealed set features (1,000, full scope)" 60 "$(nfeat $F1/features 1000)" \
    -v DATASET=sciq,$PS,STAGES=extract,EXTRA_OVERRIDES="$FRESHOV features.min_free_disk_gb=5 $OFF"
cpu "C4 hashes after re-extraction (must be identical)" \
    "import json,sys; d=json.load(open('docs/a19_fresh_hashes_after.json')); sys.exit(0 if d['differences']==[] and d['features_complete_full_scope'] else 1)" \
    python scripts/a19_fresh_hashes.py after
job "J4 FT7k5 scored once on the first sealed set" 60 "$(summ $O/sciq/a18_ft_g40k_7k5/eval/sciq_fresh/summary.json)" \
    -v DATASET=sciq,$PS,RUN=a18_ft_g40k_7k5,STAGES=eval_fresh,EXTRA_OVERRIDES="$FT_OV"
cpu "C5 A19 tables" "$(summ docs/final_results_a19.json docs/final_results_a19.md)" python scripts/final_tables_a19.py
a17_unchanged
tail -60 "$LOG" | grep -v "^20" | sed 's/^/    /' >&2
log "ALL DONE: docs/label_sensitivity_sciq.md, docs/final_config_a19.md, docs/a19_fresh_hashes_{before,after}.json, docs/final_results_a19.md"
