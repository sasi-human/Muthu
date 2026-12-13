# Kaggle fine-tuning plan: Mimir-1.6B / Meta LCM-compatible base

## Recommended starting checkpoint

Use [`mimir-lcm/Mimir-1.6B-Instruct`](https://huggingface.co/mimir-lcm/Mimir-1.6B-Instruct)
for the first MUTHU chat-assistant adaptation. Its model card provides the
Meta-LCM-compatible `model.pt`, inference code, and explicit `User turn.` /
`Assistant turn.` prompt markers. The card reports MIT licensing. Mimir is a
third-party checkpoint built on Meta's LCM architecture, not a checkpoint
published by Meta itself.

The companion [`mimir-lcm/Mimir-1.6B`](https://huggingface.co/mimir-lcm/Mimir-1.6B)
is the pure-pretrained base. Prefer it if doing domain-adaptive pretraining
before instruction tuning, or if evaluation shows instruction tuning harmed
the desired concept-prediction behavior. For Muthu's assistant goal and limited
Kaggle budget, start with Instruct and tune small adapters/helpers.

Mimir reports pretraining on 38.8B multilingual sentences and a separate
instruction-tuning corpus of 66.8M sentences. **Do not recreate either run from
scratch.** The current public-data pilot is for loader/adapter validation and
initial Muthu-specific experiments, not full-quality adaptation.

## Target parameter accounting

The new MUTHU blueprint targets:

- ~1.6B pretrained LCM backbone (active per forward pass).
- ~0.9B conditional experts/helpers (sparsely activated).
- ~2.5B total stored parameters.

Context memory is runtime state/cache, not another 2.5B weight block. Keep
base + conditional module sizes visible in the model report; don't describe the
target as 1.6B + 2.5B.

The blueprint's proposed Mamba/GLA/MoE trunk differs from Meta/Mimir's released
LCM implementation. For a cost-conscious first pass, preserve the compatible
1.6B backbone and train small adapters/helpers on top. Do not replace the
pretrained trunk with the custom architecture unless we explicitly choose to
train/transfer those weights separately.

## Data compatibility

- Use the exact SONAR encoder/revision and preprocessing expected by the
  Mimir checkpoint.
- `data/encoded/*.npz` now keeps both **raw SONAR** vectors (`input`, `action`,
  `target`) and **unit-normalized** vectors (`input_unit`, `action_unit`,
  `target_unit`).
- Prefer raw arrays when loading a pretrained checkpoint, unless its registered
  model card explicitly applies a particular normalizer. Meta LCM's repository
  provides a fitted robust center/scale `SonarNormalizer`; do not substitute
  L2-unit normalization for it.
- Stack Exchange QA text is segmented with the checkpoint's `User turn.` and
  `Assistant turn.` markers. Keep turn boundaries intact in any prompt/target
  builder.
- The Stack Exchange sidecar preserves question/answer authors, canonical URLs,
  and each post's `content_license`; keep it in any Kaggle bundle. Synthetic
  Stage-3 rows remain explicitly marked.

## Kaggle sequence

1. Finish CPU SONAR encoding locally; no GPU or paid service needed for this.
2. Export the supervised Stage-2 examples to Meta LCM's parquet schema with
   `python train/export_mimir_parquet.py`.
3. Package with `python train/package_kaggle_data.py`.
4. Upload the zip as a **private Kaggle Dataset** and attach it to the notebook.
5. In Kaggle, unzip to `/kaggle/working/muthu-data` and copy
   `mimir_parquet/muthu_finetuning_data.yaml` into the Meta repo's
   `lcm/datacards/` folder. Download the public `model.pt` to the path in
   `reports/mimir_instruct_model_card.yaml`, then copy that asset card into
   `lcm/cards/`.
6. In `recipes/train/finetune/two_tower.yaml`, point `training_data` and
   `validation_data` at `muthu_finetuning_data=train` and
   `muthu_finetuning_data=validation` (instead of the sample Cosmopedia card).
7. Check the actual Kaggle GPU type, available VRAM, and session/quota limits
   before loading weights.
8. First validate checkpoint loading and run inference on a tiny batch.
9. Freeze the 1.6B Instruct base; train a small adapter/flow/helper prototype,
   saving frequent checkpoints to `/kaggle/working` and exporting before session end.
10. Evaluate held-out concept cosine, SONAR round-trip quality, and task metrics.
   Scale dataset size and trainable capacity only after this gate passes.

A full 1.6B optimizer fine-tune may exceed free Kaggle VRAM once gradients,
optimizer states, and activations are included. Start frozen-base/adapter-first;
measure actual memory on the selected Kaggle accelerator. Kaggle quotas and
available accelerators vary, so this plan does not assume a specific free tier.

## Public references

- Meta LCM paper/code: https://github.com/facebookresearch/large_concept_model
- Mimir 1.6B model card/checkpoint: https://huggingface.co/mimir-lcm/Mimir-1.6B
- Mimir 1.6B Instruct (separate checkpoint): https://huggingface.co/mimir-lcm/Mimir-1.6B-Instruct
