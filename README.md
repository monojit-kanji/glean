# TrackLGD in PyTorch

A reimplementation of **TrackLGD** (Kong et al., *Information Sciences* 758, 2027): a multiplex-graph GATv2 probe over every layer's hidden states and top-k attention edges, with LA2 layer attention and Beta calibration. It detects hallucinated LLM answers on TruthfulQA, TriviaQA, SciQ and HaluEval.

- Method summary, results to reproduce, and **every assumption**: [docs/paper_notes.md](docs/paper_notes.md)
- Dataset inspection and the common data format: [docs/data_notes.md](docs/data_notes.md)

## Closing the gap to the paper

- [docs/gap_audit.md](docs/gap_audit.md): line-by-line comparison with the paper, with the mismatches ranked by impact.
- [docs/label_check_truthfulqa.md](docs/label_check_truthfulqa.md) and [docs/label_check_sciq.md](docs/label_check_sciq.md): manual checks of 30 labels each.
- [docs/experiment_plan.md](docs/experiment_plan.md): ordered runs with their exact `qsub` commands, using `run_experiment.pbs` and `configs/experiments/*.yaml`.
- `scripts/select_on_val.py`: picks between runs on validation only.
- `scripts/aggregate_results.py`: collects every run into `results/all_results.{csv,md}` and `results/final_table.md` (baseline / previous final / new final / paper / gap / 95% CI / length baselines).

Second round (reconstructing what the paper leaves out):

- [docs/related_work_protocols.md](docs/related_work_protocols.md): labeling, prompts, splits, models and SciQ format in the papers TrackLGD builds on, with sources.
- [docs/architecture_reconstruction.md](docs/architecture_reconstruction.md): why 86K parameters is impossible as described; candidate architectures (`scripts/count_params.py`).
- [docs/model_version.md](docs/model_version.md): Mistral v0.1 / v0.2 / v0.3 evidence.
- [docs/sciq_format.md](docs/sciq_format.md): open vs support passage vs multiple choice; `scripts/class_balance.py`.
- [docs/truthfulqa_labels.md](docs/truthfulqa_labels.md): BLEURT / official / strict-judge labelers and the blind 40-example check (`scripts/score_labels.py`).
- [docs/final_config.md](docs/final_config.md): decision rules fixed before the runs, ordered `qsub` commands, cache and disk costs.
- [docs/run_log.md](docs/run_log.md): every configuration evaluated on validation, including the ones that lost.

## Project structure

```
TrackLGD/
├── configs/
│   ├── default.yaml          # all settings (paths, LLM presets, graph, probe, training, eval)
│   └── truthfulqa.yaml  triviaqa.yaml  sciq.yaml  halueval.yaml   # per-dataset overrides
├── src/
│   ├── data/
│   │   ├── loaders.py        # 4 raw datasets -> one common question format
│   │   ├── prepare.py        # step 1: write data/processed/<ds>/questions.jsonl
│   │   ├── labeling.py       # ROUGE-L / alias matching -> fact (0) / hallucination (1)
│   │   ├── splits.py         # seeded, label-stratified 700/150/rest (70/15/15 for TruthfulQA)
│   │   └── graph_dataset.py  # cached features -> padded multiplex-graph batches
│   ├── features/
│   │   ├── llm.py            # offline model/tokenizer loading, prompts
│   │   ├── generate.py       # step 2: LLM answers + labels + split.json   (GPU, resumable)
│   │   └── extract.py        # step 3: hidden states + top-k attention cache (GPU, resumable)
│   ├── models/tracklgd.py    # TrackLGD probe (Eqs. 1-10), pure PyTorch, no torch_geometric
│   ├── utils/                # config, seeding, logging, checkpointing, metrics, calibration
│   ├── train.py              # step 4: training entry point (--config, --dataset)
│   └── evaluate.py           # step 5: AUROC/F1/ECE/Brier, calibration, layer scores, cross-dataset
├── scripts/download_models.py  # run on the LOGIN node: fetch weights into hf_cache/
├── run_tracklgd.pbs          # PBS job: steps 1-5 for one dataset
├── requirements.txt
└── docs/                     # paper_notes.md, data_notes.md
```

Everything below is created at run time: `data/processed/`, `cache/`, `outputs/`, `logs/` and `hf_cache/`.

## Setup (login node)

```bash
cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
source /apps/compilers/anaconda3/etc/profile.d/conda.sh
conda create -y -n tracklgd python=3.11
conda activate tracklgd
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# All three paper LLMs are gated: accept the licence on each Hugging Face model page, then
huggingface-cli login            # or: export HF_TOKEN=hf_...
python scripts/download_models.py                                      # Mistral-7B-Instruct only (~14.5 GB)
# python scripts/download_models.py --presets llama3-8b-instruct gemma2-9b   # ~16 GB + ~18.5 GB
```

The weights go to `hf_cache/`. The PBS job sets `HF_HOME` there and turns on `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE` / `HF_DATASETS_OFFLINE`, so compute nodes never need the internet.

## Submitting jobs

The job runs prepare → generate → extract → train (5 seeds) → evaluate for one dataset.

```bash
cd "/Data4/da_25201811/M.Tech Project/TrackLGD"
qsub -v DATASET=truthfulqa run_tracklgd.pbs
qsub -v DATASET=triviaqa   run_tracklgd.pbs
qsub -v DATASET=sciq       run_tracklgd.pbs
qsub -v DATASET=halueval   run_tracklgd.pbs
```

**Run one job at a time** (GPU policy below). `workq` would allow 2 running jobs per user, but a second TrackLGD job exits at start while another is running. To queue several, chain them so each starts only after the previous one has ended: `J=$(qsub ...); qsub -W depend=afterany:$J ...`.

**Optional variables:**

| Variable | Default | Example |
|---|---|---|
| `LLM` | `mistral-7b-instruct` | `qsub -v DATASET=sciq,LLM=llama3-8b-instruct run_tracklgd.pbs` (or `gemma2-9b`) |
| `EXTRA_OVERRIDES` | none | `-v DATASET=sciq,EXTRA_OVERRIDES="train.seeds=[0] train.epochs=3"` (quick test) |
| `CONDA_ENV` | `tracklgd` | |

**GPU policy (2026-11-02, after an HPC MIG-usage notice).** This cluster is one node (`master`, 8 GPUs). PBS only counts `ngpus` and never assigns a device: inside a job `CUDA_VISIBLE_DEVICES` is unset and every GPU is visible. So all TrackLGD jobs use **one fixed MIG slice (`MIG-c747c071-8b61-5993-a5e0-33f4b566bd6e`, set only in `pbs_gpu_policy.sh`) and one job at a time**. At job start, `pbs_gpu_policy.sh`:
- **refuses a per-job device choice:** a job stops if it was submitted with `MIG_UUID` or with `CUDA_VISIBLE_DEVICES` set;
- **checks for another running job:** a job stops if another of your TrackLGD jobs is running or exiting (`qstat -w -u $USER`, job names `tracklgd*`);
- **holds a lock:** it takes an exclusive lock (`.tracklgd_gpu.lock`) for the job's whole lifetime, so two jobs that start in the same second can't both run;
- **sets the slice:** it exports `CUDA_VISIBLE_DEVICES` to the fixed slice and logs it.

To change the slice, edit the one line in `pbs_gpu_policy.sh` (and tell HPC). Never run GPU work on the login node; local checks run CPU-only (`CUDA_VISIBLE_DEVICES=""`).

**Resuming.** Every stage resumes. Existing generations and feature files are skipped, training restarts from `last.pt`, and finished seeds (`done.json`) are skipped. If a job is killed, resubmit the same command.

### Ablations and cross-dataset runs

Run these inside a PBS job (or a PBS interactive session, `qsub -I`), never on the login node. Probe-only changes reuse the feature cache.

```bash
python -m src.train    --dataset sciq --override model.use_la2=false train.run_name=no_la2   # Table 4
python -m src.evaluate --dataset sciq --override model.use_la2=false train.run_name=no_la2
python -m src.train    --dataset sciq --override "graph.layers=[19]" train.run_name=layer19   # Table 3
python -m src.evaluate --dataset halueval --eval-dataset sciq                                 # Fig. 6
python -m src.train    --dataset sciq --override train.entropy_lambda=0.01 train.run_name=lam001
```

## Where outputs go

| What | Path |
|---|---|
| Job stdout / stderr | `logs/<dataset>_<llm>_<jobid>.out` / `.err` (plus PBS's own `tracklgd.o<jobid>` in the submit dir) |
| Question pool | `data/processed/<dataset>/questions.jsonl`, `manifest.json` (sha256 of sources) |
| Generations, labels, split | `cache/<llm>/<dataset>/generations.jsonl`, `split.json`, `generate.log` |
| Feature cache | `cache/<llm>/<dataset>/features/<id>.pt`, `index.json`, `extract.log` |
| Checkpoints | `outputs/<llm>/<dataset>/<run_name>/seed<k>/last.pt` (resume), `best.pt` (best val AUROC) |
| Training logs / metrics | `.../seed<k>/train.log`, `history.csv` (per epoch), `metrics.json`, `config.json`, `done.json` |
| Evaluation | `outputs/<llm>/<dataset>/<run_name>/eval/<eval_dataset>/summary.json`, `summary.csv`, `seed<k>_metrics.json`, `seed<k>_predictions.csv`, `layer_scores.csv`, `evaluate.log` |

## Expected outputs

- **`summary.csv`** reports mean ± std over 5 seeds for test AUROC, F1, AUPR, accuracy, ECE and Brier, plus ECE/Brier after temperature, isotonic and Beta calibration.
- **Paper targets** (Mistral-7B, Table 2): AUROC ≈ 0.91 (TruthfulQA), 0.93 (TriviaQA), 0.91 (SciQ), 0.94 (HaluEval).
- **Test-set size.** With ~150 test examples, expect ±0.03–0.05 run-to-run differences. `seed<k>_metrics.json` gives a bootstrap 95% CI.
- **`layer_scores.csv`** holds the LA2 β^(l) per layer (Fig. 3); the paper reports peaks in the middle-to-late layers.
- **`length_baseline_auroc_answer_tokens`** is the AUROC of answer length alone. On HaluEval with provided answers it will be ~0.97 (see docs/data_notes.md). Compare TrackLGD against it.
- **Train log lines** look like `epoch=12 | loss=… | ce=… | entropy=… | val_auroc=0.9… | lr=… *` (`*` = new best).

## GPU and memory

**GPU:** every job uses one fixed MIG slice (`MIG-c747c071-8b61-5993-a5e0-33f4b566bd6e`, set only in `pbs_gpu_policy.sh`) and one job at a time (see "GPU policy" above). Earlier versions of this README listed several hand-picked slices with a per-job `MIG_UUID` override, and advised two jobs at once. Both were removed after the HPC MIG-usage notice (2026-11-01/02).

**Memory plan for a 3g.40gb slice (~39.5 GB):**

| Stage | Peak GPU memory | Notes |
|---|---|---|
| Generate / extract, Mistral-7B or Llama-3-8B | ~15–17 GB weights + 1–3 GB activations | bf16, eager attention, generation batch 16, extraction batch 8, ≤512 tokens |
| Generate / extract, Gemma-2-9B | ~19 GB + ~3 GB | Lower `features.batch_size` to 4 if you ever hit an OOM |
| Probe training | ~3–8 GB | Batch 16 (paper value), bf16 autocast. The probe has 1.42 M params with d_model 4096 (1.05 M of them in the projection, 0.37 M in the rest). The paper's Table 7 says 86 K, which cannot include a 4096→256 projection, so their exact layer sizes are unknown |

If you raise `features.max_seq_len` or the batch size and run out of memory, use `train.batch_size=8 train.grad_accum_steps=2` (same effective batch; see docs/run_log.md, row 22r). Architecture G (4 heads × 256) needs `train.batch_size=4 train.grad_accum_steps=4`.

## Before you run, check these

1. **Disk space is the main risk.** `/Data4` has ~176 GB free (95% used).
   - The feature cache stores every layer's hidden states for every token: about 32 × 4096 × 2 bytes ≈ 0.26 MB per token.
   - At ~60–80 tokens per QA pair that is ~15–20 GB per dataset, so **~70–80 GB for all four datasets with one 7B model**. Gemma-2-9B needs a little more.
   - `extract.py` estimates the size and stops if it would leave less than 20 GB free. To use another disk, set `paths.cache_dir` (e.g. `EXTRA_OVERRIDES="paths.cache_dir=/apps/scratch/<you>/tracklgd_cache"`, if you have write access there).
   - Delete `cache/<llm>/<dataset>/features/` once you are done with an LLM.
2. **No original PBS script was found.** I searched your home directory for `*.pbs` files and `#PBS` lines. `run_tracklgd.pbs` is built from the cluster's actual settings (`workq`, 32 GB per-job memory cap, `/apps/compilers/anaconda3` conda, no CUDA modules needed because PyTorch wheels bundle CUDA). If you have a template with extra module loads or directives, tell me its path and I'll merge it.
3. **GPU:** submit without any device variable, one job at a time. The job uses the fixed slice from `pbs_gpu_policy.sh`, and the first lines of its log show it.
4. **Hugging Face access.** Accept the licences for Mistral-7B-Instruct-v0.2, Meta-Llama-3-8B-Instruct and gemma-2-9b, log in, then run `download_models.py` on the login node.
5. **`PROJECT_DIR` in the PBS script** defaults to `/Data4/da_25201811/M.Tech Project/TrackLGD`. The path contains a space; it is quoted everywhere, but keep the quotes if you edit it.
6. **Quick dry run first (recommended).** `qsub -v DATASET=sciq,EXTRA_OVERRIDES="train.seeds=[0] train.epochs=2" run_tracklgd.pbs` exercises the whole pipeline. The generated answers and features are kept and reused by the full run, but **delete `outputs/mistral-7b-instruct/sciq/` before the full run**, or seed 0 will be skipped as already finished.
7. **Check label quality.** Before trusting the metrics, open `cache/<llm>/<dataset>/generations.jsonl` and read ~30 answers and their labels; the paper doesn't describe its labeling (see A4). `split.json` shows the class balance.
8. **Entropy weight.** λ = 1 (as in the paper) makes the entropy term much larger than the cross-entropy. If validation AUROC stays near 0.5, try `train.entropy_lambda=0.01` (assumption A16).
