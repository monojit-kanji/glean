# Which Mistral-7B-Instruct version? (Step 2)

**Short answer:** the paper cannot tell v0.1, v0.2 and v0.3 apart. The only direct clue, the citation, points to **v0.1**. We use **v0.2**.

## The three versions

All details below are from the configs on huggingface.co, fetched 2026-10-30:

| | v0.1 | v0.2 (ours) | v0.3 |
|---|---|---|---|
| Released on HF | 2023-09-27 | 2023-12-11 | 2024-05-22 |
| Layers × hidden | 32 × 4096 | 32 × 4096 | 32 × 4096 |
| Heads / KV heads | 32 / 8 | 32 / 8 | 32 / 8 |
| Vocabulary | 32,000 | 32,000 | **32,768** |
| rope_theta | 1e4 | 1e6 | 1e6 |
| Sliding window | **4,096** | none | none |
| generation_config | bos/eos only | bos/eos only | bos/eos only |

## Evidence in the paper and its lineage

| Clue | What it says | Points to |
|---|---|---|
| Citation [30] | Jiang et al., "Mistral 7B", arXiv:2310.06825 (Oct 2023). This paper describes the v0.1 release | **v0.1** (weak: v0.2 / v0.3 have no separate paper and are routinely cited this way) |
| Name | Sec. 4.1: "Mistral-7B-Instruct"; Table 2 and Table 7: "Mistral-7B". CausalGaze: "Mistral-7B" only | Instruct, version not given. Note Gemma2-9B in the same paper is the **base** model |
| Dimensions | Table 7: D = 4096 (copied from HaluGNN's Llama2 example) | all three |
| Layers | Table 3: U = {0, …, 31}, i.e. 32 layers | all three |
| Dates | TrackLGD received 2026-03-17; CausalGaze (ACL 2026 Findings), whose Mistral rows TrackLGD reuses | any |
| Decoding "defaults" (T = 0.6, top-p 0.9) | Not in any Mistral version's generation_config | none; the setting came from elsewhere (docs/related_work_protocols.md §2) |
| Reported accuracy / hallucination rate | Not reported anywhere in TrackLGD, HaluGNN or CausalGaze | – |
| Context length | Our sequences are < 512 tokens, below v0.1's 4,096 sliding window, so the window never matters | – |

**Conclusion:** the evidence can't distinguish the versions. v0.1 is the most literal reading of the citation, nothing more. Version also isn't a likely cause of the SciQ gap: an independent paper using Mistral-7B-v0.1 (base) reports a SciQ AUROC of 0.771 (Semantic Density). Our setup stays at **v0.2**, and v0.1 is offered as an optional control.

## How to switch (optional, Phase G in docs/final_config.md)

```bash
python scripts/download_models.py --presets mistral-7b-instruct-v0.1          # login node, ~14.5 GB
qsub -v DATASET=sciq,EXP=hs_prompt,LLM=mistral-7b-instruct-v0.1 run_experiment.pbs
```

- **Presets:** `llm_presets` now includes `mistral-7b-instruct-v0.1` and `mistral-7b-instruct-v0.3`.
- **Cost:** a version change needs **new answers and new features** (`cache/mistral-7b-instruct-v0.1[__tag]/`). The probe is unchanged, because all versions are 32 × 4096. Expect ~35 min and ~15 GB of features per dataset, plus the 14.5 GB download.
- **Comparing results:** the answers change, so validation AUROC is not comparable to the v0.2 runs. A version change can be reported as a sensitivity check, not selected by score.
