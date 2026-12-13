"""Export Stage-2 QA samples as Meta LCM/Mimir-compatible Parquet.

Requires `pyarrow` (pip install pyarrow). It consumes the raw-SONAR NPZ shards
and aligned JSONL sidecars made by `prepare_data.py encode`. Each QA group is
reassembled into a variable-length prompt/response sequence pair expected by
Meta LCM's Parquet dataloader.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterator

import numpy as np

DIM = 1024


def iter_stage2_examples(input_dir: Path) -> Iterator[dict[str, Any]]:
    """Group sidecar/embedding rows into instruction prompt-target sequences."""
    groups: dict[str, dict[str, Any]] = {}
    for npz_path in sorted(input_dir.glob("stage2_*.npz")):
        sidecar_path = npz_path.with_suffix(".jsonl")
        if not sidecar_path.is_file():
            raise FileNotFoundError(f"missing sidecar for {npz_path}")
        split = npz_path.name.split("_")[1]
        sidecars = [json.loads(line) for line in sidecar_path.read_text(encoding="utf-8").splitlines() if line]
        with np.load(npz_path) as data:
            if data["target"].shape != (len(sidecars), DIM):
                raise ValueError(f"sample/embedding mismatch in {npz_path}")
            for i, meta in enumerate(sidecars):
                if meta.get("kind") != "text" or meta.get("synthetic"):
                    continue
                group_id = str(meta["group_id"])
                group = groups.setdefault(group_id, {
                    "split": split,
                    "items": [],
                    "source_metadata": meta.get("source_metadata", {}),
                    "source_id": meta.get("source_id", ""),
                })
                if group["split"] != split:
                    raise ValueError(f"group {group_id} leaked across splits")
                group["items"].append((
                    int(meta["position"]),
                    str(meta["target_text"]),
                    np.asarray(data["target"][i], dtype=np.float32),
                ))

    for group_id, group in groups.items():
        items = sorted(group["items"], key=lambda item: item[0])
        texts = [item[1] for item in items]
        try:
            marker_idx = texts.index("Assistant turn.")
        except ValueError:
            # Non-instruction stage2 records are not Mimir SFT examples.
            continue
        prompt_items = items[:marker_idx]
        target_items = items[marker_idx + 1:]
        if not prompt_items or not target_items:
            continue
        yield {
            "split": group["split"],
            "group_id": group_id,
            "source_id": group["source_id"],
            "prompt_sentences": [item[1] for item in prompt_items],
            "prompt_sentences_sonar_emb": [item[2].tolist() for item in prompt_items],
            "text_sentences": [item[1] for item in target_items],
            "text_sentences_sonar_emb": [item[2].tolist() for item in target_items],
            "attribution": group["source_metadata"],
        }


def export_mimir_parquet(input_dir: Path, output_dir: Path) -> dict[str, Any]:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("install pyarrow to export Mimir Parquet: pip install pyarrow") from exc

    examples = list(iter_stage2_examples(input_dir))
    if not examples:
        raise ValueError("no Stage-2 instruction examples found in encoded shards")

    counts: dict[str, int] = {"train": 0, "validation": 0, "test": 0}
    output_dir.mkdir(parents=True, exist_ok=True)
    embedding_type = pa.list_(pa.list_(pa.float32(), list_size=DIM))
    text_type = pa.list_(pa.string())
    for split in counts:
        split_examples = [example for example in examples if example["split"] == split]
        if not split_examples:
            continue
        split_dir = output_dir / f"split={split}"
        split_dir.mkdir(parents=True, exist_ok=True)
        table = pa.table({
            "prompt_sentences_sonar_emb": pa.array(
                [example["prompt_sentences_sonar_emb"] for example in split_examples], type=embedding_type
            ),
            "prompt_sentences": pa.array(
                [example["prompt_sentences"] for example in split_examples], type=text_type
            ),
            "text_sentences_sonar_emb": pa.array(
                [example["text_sentences_sonar_emb"] for example in split_examples], type=embedding_type
            ),
            "text_sentences": pa.array(
                [example["text_sentences"] for example in split_examples], type=text_type
            ),
            "split": pa.array([split] * len(split_examples), type=pa.string()),
        })
        pq.write_table(table, split_dir / "part-00000.parquet", compression="zstd")
        with (split_dir / "attribution.jsonl").open("w", encoding="utf-8") as f:
            for example in split_examples:
                f.write(json.dumps({
                    "group_id": example["group_id"],
                    "source_id": example["source_id"],
                    "attribution": example["attribution"],
                }, ensure_ascii=False) + "\n")
        counts[split] = len(split_examples)

    # Card is copied into the official LCM repo's datacards directory on Kaggle.
    card = {
        "name": "muthu_finetuning_data",
        # The Kaggle bundle README extracts to this stable working-dir path.
        "parquet_path": {"local": "/kaggle/working/muthu-data/mimir_parquet"},
        "source_column": "prompt_sentences_sonar_emb",
        "source_text_column": "prompt_sentences",
        "source_suffix_text": "Assistant turn.",
        "target_column": "text_sentences_sonar_emb",
        "target_text_column": "text_sentences",
        "target_suffix_text": "End of text.",
        "split_to_row_groups": True,
    }
    card_path = output_dir / "muthu_finetuning_data.yaml"
    try:
        import yaml
        card_path.write_text(yaml.safe_dump(card, sort_keys=False), encoding="utf-8")
    except ImportError:
        # YAML is simple; keep a deterministic hand-written fallback.
        card_path.write_text(
            "name: muthu_finetuning_data\n"
            "parquet_path:\n  local: /kaggle/working/muthu-data/mimir_parquet\n"
            "source_column: prompt_sentences_sonar_emb\n"
            "source_text_column: prompt_sentences\n"
            "source_suffix_text: 'Assistant turn.'\n"
            "target_column: text_sentences_sonar_emb\n"
            "target_text_column: text_sentences\n"
            "target_suffix_text: 'End of text.'\n"
            "split_to_row_groups: true\n",
            encoding="utf-8",
        )

    report = {
        "format": "Meta LCM Parquet finetuning schema",
        "base_checkpoint_recommendation": "mimir-lcm/Mimir-1.6B-Instruct",
        "dimension": DIM,
        "examples_by_split": counts,
        "datacard": str(card_path),
        "note": "Raw SONAR vectors; let the registered Mimir/LCM normalizer handle them.",
    }
    (output_dir / "mimir_export_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/encoded"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/mimir_parquet"))
    args = parser.parse_args(argv)
    print(json.dumps(export_mimir_parquet(args.input_dir, args.output_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
