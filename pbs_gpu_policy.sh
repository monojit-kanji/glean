# GPU policy for every TrackLGD PBS job (sourced by run_experiment.pbs and run_tracklgd.pbs).
#
# This cluster is one node ("master", 8 GPUs). PBS only counts ngpus and never assigns a
# specific GPU or MIG slice, so the job itself must choose one. Policy (2026-11-02, after the
# HPC MIG-usage notice): ALL TrackLGD jobs use ONE fixed MIG slice, and only ONE job runs at
# a time. The slice is defined here and nowhere else; there is no per-job override.

TRACKLGD_MIG_SLICE="MIG-c747c071-8b61-5993-a5e0-33f4b566bd6e"   # GPU 2, MIG device 0, 3g.40gb

tracklgd_gpu_setup() {
  # 1. no per-job device choice
  if [ -n "${MIG_UUID:-}" ]; then
    echo "MIG_UUID is not allowed: every TrackLGD job uses the fixed slice in pbs_gpu_policy.sh." >&2
    exit 2
  fi
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    echo "CUDA_VISIBLE_DEVICES was set from outside (${CUDA_VISIBLE_DEVICES}); not allowed:" \
         "every TrackLGD job uses the fixed slice in pbs_gpu_policy.sh." >&2
    exit 2
  fi

  # 2. one job at a time: any OTHER TrackLGD job of this user running (R) or exiting (E)?
  local me others
  me="${PBS_JOBID:-local}"; me="${me%%.*}"
  if ! others=$(qstat -w -u "$USER" 2>/dev/null | awk -v me="$me" '
        $1 ~ /^[0-9]+/ && $4 ~ /^tracklgd/ && ($10 == "R" || $10 == "E") {
          id = $1; sub(/\..*/, "", id); if (id != me) print $1 " (" $4 ", state " $10 ")" }'); then
    echo "could not run qstat to check for other TrackLGD jobs; refusing to start." >&2
    exit 3
  fi
  if [ -n "$others" ]; then
    echo "another TrackLGD job is already running, and only one may run at a time:" >&2
    echo "$others" >&2
    echo "this job (${PBS_JOBID:-local}) exits without doing anything; resubmit it when that job has finished." >&2
    exit 3
  fi
  # backstop for two jobs starting in the same second: an exclusive lock held for the whole
  # job (released automatically when the job ends, also on a crash). Single node, local disk.
  exec 9> "$PROJECT_DIR/.tracklgd_gpu.lock"
  if ! flock -n 9; then
    echo "another TrackLGD job holds $PROJECT_DIR/.tracklgd_gpu.lock; only one may run at a time." \
         "This job exits without doing anything; resubmit it later." >&2
    exit 3
  fi

  # 3. the fixed slice
  export CUDA_VISIBLE_DEVICES="$TRACKLGD_MIG_SLICE"
  echo "GPU: fixed TrackLGD slice CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} (pbs_gpu_policy.sh); one job at a time"
}
