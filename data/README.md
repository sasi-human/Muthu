# MUTHU training data setup

The current studio now has a bounded **data-pipeline pilot**: 500 Wikipedia
rows, up to 100 accepted-answer Stack Overflow Python Q&As, and 2,048 clearly
synthetic Stage-3 transitions. Normalization retained 219 Wikipedia pages and
95 Q&As after filtering. This pilot validates ingestion only; it is nowhere
near enough to train the custom 2.5B model.

Raw corpora, normalized JSONL, and encoded shards are gitignored. On a clean
clone, rerun the public-pilot fetch command below to recreate the same bounded
source mix (the Wikipedia revision and licenses are recorded in
`data/provenance.json`). No HF token, paid API, or GPU is required for this step.

## Blueprint curriculum

| Stage | Intended inputs | Normalized representation |
|---|---|---|
| `stage1` | Clean Wikipedia / licensed blogs | sentence sequences for adjacent-concept prediction |
| `stage2` | Forums, Stack Overflow, YouTube captions | cleaned prose/captions; code blocks are extracted and preserved separately, never split into prose |
| `stage3` | Simulated environments | explicit `(state, action, next_state, reward, vitals)` transitions |

All records are assigned a deterministic **group-level** 90/5/5 train,
validation, test split, so sentences from one article/post/episode cannot leak
across splits. Duplicate text is removed by content hash within curriculum
stage. Raw data paths are local and gitignored.

## 1. Fetch the bounded public pilot

This fetcher downloads a reproducible small sample from public sources, keeps
attribution, and writes the active manifest/provenance files. It uses no HF
token, paid inference API, or GPU:

```bash
python train/fetch_public_pilot.py \
  --wiki-records 500 --stackoverflow-records 100 \
  --synthetic-episodes 128 --synthetic-steps 16 --seed 42
```

It fetches Wikipedia rows at a pinned dataset revision, uses the unauthenticated
Stack Exchange API while preserving per-post license and author URLs, then
creates explicitly synthetic Stage-3 transitions. Do not treat this pilot as
training-scale data.

## 2. Generate more Stage-3 simulator data (optional)

The simulator is synthetic and validates only the dynamics-data plumbing; it is
not a substitute for real curriculum data or evaluation:

```bash
python train/generate_simulated_data.py \
  --output data/raw/simulated_transitions.jsonl --episodes 256 --steps 32 --seed 42
```

The public-pilot script already configures this source in `data/sources.json`.
Keep its synthetic flag in all reports.

## 3. Add your permitted source files

Accepted formats are JSONL, JSON list/object, CSV, and plain text (one document
per non-empty line). Example `data/sources.json`:

```json
{
  "schema_version": 1,
  "sources": [
    {
      "id": "wiki_sample",
      "path": "raw/wiki.jsonl",
      "format": "jsonl",
      "stage": "stage1",
      "kind": "prose",
      "language": "eng_Latn"
    },
    {
      "id": "stackoverflow_sample",
      "path": "raw/stackoverflow.jsonl",
      "format": "jsonl",
      "stage": "stage2",
      "kind": "stackoverflow",
      "preserve_code": true
    },
    {
      "id": "simulation_v1",
      "path": "raw/simulated_transitions.jsonl",
      "format": "jsonl",
      "stage": "stage3",
      "kind": "simulated_transition"
    }
  ]
}
```

Text rows need one of `text`, `content`, `body`, `caption`, `article`, or
`transcript`; `title` is optional. Forum/code rows can contain Markdown fences
or HTML `<pre>/<code>` blocks. These blocks are extracted to `code_blocks` and
excluded from prose segmentation.

Transition rows must contain `state`, `action`, `next_state`, optional numeric
`reward`, and optional `vitals` with `glucose`, `oxygen`, `water` values.

## 4. Normalize

```bash
python train/prepare_data.py normalize \
  --manifest data/sources.json --output-dir data/processed --seed 42
```

The command writes `stage1.jsonl`, `stage2.jsonl`, `stage3.jsonl`, and
`prepare_report.json`. It fails clearly if no sources are configured, an input
is missing, or a record format is invalid. The report counts accepted,
rejected, and duplicate records per stage.

## 5. Encode with the attached SONAR bridge

Start the bridge separately (`conda activate sonar && python
models/sonar_server.py --port 8771`), then:

```bash
python train/prepare_data.py encode \
  --input-dir data/processed --output-dir data/encoded \
  --bridge-url http://127.0.0.1:8771 --batch-size 16 --shard-size 2048
```

Bounded NPZ shards contain raw SONAR `input`, `action`, `target` vectors plus
`input_unit`, `action_unit`, `target_unit`, `reward`, `is_transition`, and
`[glucose, oxygen, water]` vitals. Raw arrays are for pretrained Mimir/Meta LCM
normalization; unit arrays serve the custom cosine-space runtime. For language
rows, input is the previous sentence (or title / first sentence for the first
row) and target is the current sentence. For simulation rows, arrays encode
state, action, and next state. JSONL sidecars retain source attribution/license
metadata. Encoding is batched and shard-bounded to cap RAM.

## 6. Prepare Kaggle fine-tuning

The project targets the pretrained `mimir-lcm/Mimir-1.6B` Meta-LCM-compatible
base, not from-scratch 1.6B pretraining. The current bounded pilot is only for
loader/adapter smoke tests; it is not enough for a quality release. See
[`docs/kaggle_mimir_finetune.md`](../docs/kaggle_mimir_finetune.md).

Before using Kaggle:

1. Finish encoding and inspect raw SONAR vector shapes/distributions. Use the
   exact checkpoint normalizer; raw embeddings are kept alongside unit vectors.
2. Keep provenance and Stack Exchange author/license sidecars with the shards.
3. Export Stage-2 QA pairs to Meta LCM's Parquet schema with
   `python train/export_mimir_parquet.py` (requires `pyarrow`), then package with
   `python train/package_kaggle_data.py`.
4. Upload the bundle privately to Kaggle (the scripts do not use Kaggle
   credentials or perform a cloud upload); keep provenance and attributions.
5. Copy the Parquet datacard into Meta LCM's `lcm/datacards/`; download the
   public Mimir-Instruct checkpoint and register the provided asset-card template.
6. Inspect the actual free accelerator and VRAM. Start with Mimir-Instruct
   frozen and a small adapter/helper; save checkpoints to `/kaggle/working`.
7. Expand licensed task data only after the loader and held-out gates pass.

No GPU has been started in this studio; SONAR shard encoding runs CPU-only.
