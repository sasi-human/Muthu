"""Package precomputed MUTHU concept shards for manual Kaggle Dataset upload.

No network upload or Kaggle credentials are used. The output zip contains
encoded NPZ shards, row sidecars, split/license provenance, and SHA-256
checksums. Raw text is intentionally not included by default.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package(input_dir: Path, output_zip: Path, data_dir: Path = DATA_DIR) -> dict:
    shards = sorted(input_dir.glob("*.npz"))
    sidecars = sorted(input_dir.glob("*.jsonl"))
    if not shards:
        raise ValueError(f"no encoded NPZ shards found under {input_dir}")
    if len(shards) != len(sidecars):
        raise ValueError(f"shard/sidecar count mismatch: {len(shards)} NPZ vs {len(sidecars)} JSONL")

    required = [data_dir / "sources.json", data_dir / "provenance.json"]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"required provenance file missing: {path}")

    included = [*shards, *sidecars, *required]
    model_card = ROOT / "train" / "mimir_instruct_model_card.yaml"
    if model_card.is_file():
        included.append(model_card)
    mimir_dir = data_dir / "mimir_parquet"
    if mimir_dir.is_dir():
        included.extend(sorted(path for path in mimir_dir.rglob("*") if path.is_file()))
    for report_name in ("prepare_report.json", "encode_report.json", "mimir_export_report.json"):
        report = data_dir / "processed" / report_name
        if not report.exists():
            report = data_dir / "encoded" / report_name
        if not report.exists():
            report = data_dir / "mimir_parquet" / report_name
        if report.is_file() and report not in included:
            included.append(report)

    manifest = {
        "schema_version": 1,
        "bundle": "muthu-sonar-concept-pilot",
        "contains_full_raw_corpus": False,
        "contains_training_text_fragments": True,
        "shard_count": len(shards),
        "files": [
            {
                "path": str(path.relative_to(data_dir)) if path.is_relative_to(data_dir) else path.name,
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
            for path in included
        ],
        "instructions": "Attach this zip as a private Kaggle Dataset input; review attribution/license terms before any redistribution.",
    }

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_STORED) as archive:
        for path in included:
            arcname = str(path.relative_to(data_dir)) if path.is_relative_to(data_dir) else f"reports/{path.name}"
            archive.write(path, arcname=arcname)
        archive.writestr("bundle_manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        archive.writestr(
            "KAGGLE_README.md",
            "# MUTHU SONAR concept pilot\n\n"
            "Attach this private dataset to a Kaggle Notebook, then extract it with "
            "`unzip /kaggle/input/<dataset-slug>/muthu_sonar_pilot.zip -d /kaggle/working/muthu-data`. "
            "If the Mimir Parquet export is present, copy "
            "`/kaggle/working/muthu-data/mimir_parquet/muthu_finetuning_data.yaml` into "
            "the official LCM repo's `lcm/datacards/` directory. Copy "
            "`reports/mimir_instruct_model_card.yaml` into `lcm/cards/` after updating "
            "its checkpoint path.\n\n"
            "This bundle contains precomputed 1024-d SONAR concept shards, row-level "
            "text/attribution sidecars, source manifest, and provenance. It does not "
            "include full raw corpora; sentence-level text fragments needed for model "
            "training are present. Stack Exchange author names/URLs/licenses remain "
            "in sidecars for attribution. Synthetic transitions are marked `synthetic=true`.\n\n"
            "Shards are NumPy NPZ files with raw SONAR `input`, `action`, `target` "
            "(float32, [N,1024]) plus corresponding `_unit` arrays, `reward` "
            "(float32), `is_transition` (bool), and `vitals` (float32, [N,3]). "
            "Use raw embeddings with the base checkpoint's normalizer. Sidecar JSONL "
            "has one attribution/provenance row per sample. If `mimir_parquet/` is "
            "included, its train/validation/test partitions and `muthu_finetuning_data.yaml` "
            "are ready for Meta LCM's parquet dataloader.\n\n"
            "This is a pipeline pilot, not a training-scale corpus. Check the source "
            "licenses in `provenance.json` before redistribution.\n",
        )
    manifest["output"] = str(output_zip)
    manifest["zip_size_bytes"] = output_zip.stat().st_size
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DATA_DIR / "encoded")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "kaggle" / "muthu_sonar_pilot.zip")
    args = parser.parse_args(argv)
    result = package(args.input_dir, args.output)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
