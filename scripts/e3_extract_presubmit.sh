#!/bin/bash
# §31.1a.1-3: checks BEFORE the user submits the §31-A re-extraction job (CPU only; submits NOTHING).
#  1. /Data4 free space >= 21 GB (user, 2026-12-23; GB = 10^9 bytes, as the extractor's estimate of 16.1 GB) -> else stop
#  2. no other tracklgd* job of this user is queued or running (one job at a time)
#  3. git: src/ and configs/ committed; HEAD descends from the registry commit c9daf51
#  4. the target feature folder does not exist or is empty; the protected files match §31.1a.3 -> sha256 recorded
#  5. prints the exact qsub command (the user submits it)
set -euo pipefail
cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
export CUDA_VISIBLE_DEVICES="" TMPDIR="$PWD/outputs_e3_20261223/_tmp"
mkdir -p "$TMPDIR"
FREE=$(df -B1 --output=avail /Data4 | tail -1 | tr -d ' ')
printf 'free on /Data4: %s bytes = %.2f GB = %.2f GiB\n' "$FREE" "$(echo "$FREE/1000000000" | bc -l)" "$(echo "$FREE/1073741824" | bc -l)"
if [ "$FREE" -lt 21000000000 ]; then echo "STOP: less than 21 GB free on /Data4: do not submit (tell the user)"; exit 1; fi
if qstat -u "$USER" 2>/dev/null | awk 'NR>5 && $4 ~ /^tracklgd/ {f=1} END {exit !f}'; then
  echo "STOP: another tracklgd job is queued or running:"; qstat -u "$USER"; exit 1; fi
[ -z "$(git status --porcelain -- src configs)" ] || { echo "STOP: uncommitted changes in src/ or configs/"; git status --short -- src configs; exit 1; }
git merge-base --is-ancestor c9daf51072a1805875989da7332e339c5b1b31fc HEAD || { echo "STOP: HEAD does not descend from c9daf51"; exit 1; }
echo "git HEAD $(git rev-parse HEAD) (clean src/ configs/)"
source /apps/compilers/anaconda3/etc/profile.d/conda.sh && conda activate tracklgd
python -m src.plus.e3_verify protect
cat <<'EOF'

OK. Submit (from the project folder):
qsub -v "DATASET=triviaqa,EXP=mllm,LLM=mistral-7b-instruct,STAGES=extract,EXTRA_OVERRIDES=cache_tag=mllm5kadd features.store_scope=answer generation.batch_size=64 features.min_free_disk_gb=5 llm.offload_gpu_gib=8 llm.offload_skip_if_free_gib=1000" run_experiment.pbs
After it ends: python -m src.plus.e3_verify check && python -m src.plus.e3_verify verify   (CPU)
EOF
