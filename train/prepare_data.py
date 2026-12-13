"""Manifest-driven, deterministic MUTHU corpus normalization.

This stage only reads local source files; it never downloads corpora. See
`data/README.md` for the expected input records and curriculum mapping.

Examples:
    python train/prepare_data.py normalize --manifest data/sources.json \
        --output-dir data/processed

    python train/prepare_data.py encode --input-dir data/processed \
        --output-dir data/encoded --bridge-url http://127.0.0.1:8771
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterator

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STAGES = {"stage1", "stage2", "stage3"}
TEXT_KEYS = ("text", "content", "body", "caption", "article", "transcript")
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")
CODE_FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
HTML_CODE = re.compile(r"<(pre|code)\b[^>]*>(.*?)</\1>", re.IGNORECASE | re.DOTALL)
HTML_TAG = re.compile(r"<[^>]+>")


def clean_text(value: Any) -> str:
    text = str(value or "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\t\f\v ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()


def strip_html(value: str) -> str:
    return clean_text(html.unescape(HTML_TAG.sub(" ", value)))


def extract_code_blocks(text: str) -> tuple[str, list[str]]:
    blocks = [clean_text(m.group(1)) for m in CODE_FENCE.finditer(text)]
    text = CODE_FENCE.sub(" ", text)
    for match in HTML_CODE.finditer(text):
        blocks.append(strip_html(match.group(2)))
    text = HTML_CODE.sub(" ", text)
    blocks = [b for b in blocks if b]
    return strip_html(text), blocks


def split_sentences(text: str, max_chars: int = 1800) -> list[str]:
    """Lightweight boundary split; chunk unusually long captions safely."""
    chunks: list[str] = []
    for paragraph in re.split(r"\n\s*\n", clean_text(text)):
        paragraph = clean_text(paragraph)
        if not paragraph:
            continue
        for sentence in SENTENCE_BOUNDARY.split(paragraph):
            sentence = clean_text(sentence)
            if not sentence:
                continue
            while len(sentence) > max_chars:
                cut = sentence.rfind(" ", 0, max_chars + 1)
                if cut < max_chars // 2:
                    cut = max_chars
                chunks.append(sentence[:cut].strip())
                sentence = sentence[cut:].strip()
            if sentence:
                chunks.append(sentence)
    return chunks


def stable_split(group_id: str, seed: int = 42) -> str:
    value = int.from_bytes(
        hashlib.sha256(f"{seed}:{group_id}".encode("utf-8")).digest()[:8], "big"
    ) % 10000
    if value < 9000:
        return "train"
    if value < 9500:
        return "validation"
    return "test"


def read_records(path: Path, fmt: str) -> Iterator[dict[str, Any]]:
    if fmt == "jsonl":
        with path.open(encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no}: invalid JSONL: {exc}") from exc
                if isinstance(value, dict):
                    yield value
                else:
                    yield {"text": value}
    elif fmt == "json":
        with path.open(encoding="utf-8") as f:
            value = json.load(f)
        if isinstance(value, list):
            for row in value:
                yield row if isinstance(row, dict) else {"text": row}
        elif isinstance(value, dict):
            rows = value.get("data", value.get("records", [value]))
            if not isinstance(rows, list):
                raise ValueError(f"{path}: JSON root data/records must be a list")
            for row in rows:
                yield row if isinstance(row, dict) else {"text": row}
        else:
            raise ValueError(f"{path}: expected a JSON object or list")
    elif fmt == "csv":
        with path.open(encoding="utf-8", newline="") as f:
            yield from csv.DictReader(f)
    elif fmt == "txt":
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield {"text": line.strip()}
    else:
        raise ValueError(f"unsupported input format {fmt!r}")


def _get_text(record: dict[str, Any]) -> str:
    title = clean_text(record.get("title", ""))
    # Stack Overflow QA derivatives expose question/answer separately. Keep the
    # answer attached to its question, and preserve fenced code as a distinct
    # extracted field rather than sentence-splitting code as prose.
    if record.get("instruction") or record.get("output"):
        question = clean_text(record.get("instruction", ""))
        answer = clean_text(record.get("output", ""))
        user_text = clean_text(f"{title}\n{question}" if title and title not in question else title or question)
        return clean_text(f"User turn.\n\n{user_text}\n\nAssistant turn.\n\n{answer}")

    body = ""
    for key in TEXT_KEYS:
        if record.get(key):
            body = clean_text(record[key])
            break
    return clean_text(f"{title}\n{body}" if title and body and title not in body else title or body)


def normalize_text_record(
    record: dict[str, Any],
    source: dict[str, Any],
    source_index: int,
    row_index: int,
    seed: int,
) -> dict[str, Any] | None:
    code_blocks: list[str] = []
    prompt_sentences: list[str] | None = None
    target_sentences: list[str] | None = None
    preserve_code = source.get("preserve_code", source.get("kind") in {"forum", "stackoverflow"})

    if record.get("instruction") or record.get("output"):
        # Mimir-Instruct uses explicit turn markers. Keep prompt and answer
        # boundaries so the Meta-LCM parquet export can build supervised pairs.
        title = clean_text(record.get("title", ""))
        question = clean_text(record.get("instruction", ""))
        answer = clean_text(record.get("output", ""))
        prompt_text = clean_text(f"{title}\n{question}" if title and title not in question else title or question)
        if preserve_code:
            prompt_text, prompt_code = extract_code_blocks(prompt_text)
            answer, answer_code = extract_code_blocks(answer)
            code_blocks = prompt_code + answer_code
        else:
            prompt_text, answer = strip_html(prompt_text), strip_html(answer)
        prompt_sentences = ["User turn.", *split_sentences(prompt_text)]
        target_sentences = split_sentences(answer)
        if not prompt_text or not target_sentences:
            return None
        sentences = [*prompt_sentences, "Assistant turn.", *target_sentences]
        text = "\n\n".join(sentences)
    else:
        text = _get_text(record)
        if preserve_code:
            text, code_blocks = extract_code_blocks(text)
        text = clean_text(text)
        sentences = split_sentences(text)

    min_chars = int(source.get("min_chars", 20))
    if not text or len(text) < min_chars or not sentences:
        return None

    external_id = clean_text(record.get("id", record.get("post_id", record.get("video_id", ""))))
    canonical = "\n".join(sentences)
    content_hash = hashlib.sha256(canonical.casefold().encode("utf-8")).hexdigest()
    group_id = external_id or content_hash
    source_id = str(source.get("id", f"source_{source_index}"))
    return {
        "schema_version": 1,
        "kind": "text",
        "stage": str(source["stage"]),
        "source_id": source_id,
        "group_id": f"{source_id}:{group_id}",
        "split": stable_split(f"{source_id}:{group_id}", seed),
        "content_hash": content_hash,
        "title": clean_text(record.get("title", "")),
        "text": text,
        "sentences": sentences,
        "prompt_sentences": prompt_sentences,
        "target_sentences": target_sentences,
        "code_blocks": code_blocks,
        "language": clean_text(record.get("language", source.get("language", "eng_Latn"))),
        "metadata": {
            **{
                k: record[k]
                for k in (
                    "tags", "score", "accepted", "url", "timestamp", "question_id",
                    "answer_id", "answer_url", "question_author", "question_author_url",
                    "answer_author", "answer_author_url", "content_license",
                    "answer_content_license", "dataset_id", "dataset_revision",
                )
                if k in record and isinstance(record[k], (str, int, float, bool, list))
            },
            "code_blocks": code_blocks,
        },
    }


def normalize_transition_record(
    record: dict[str, Any], source: dict[str, Any], source_index: int, row_index: int, seed: int
) -> dict[str, Any] | None:
    state = clean_text(record.get("state", record.get("observation", "")))
    action = clean_text(record.get("action", ""))
    next_state = clean_text(record.get("next_state", record.get("next_observation", "")))
    if not state or not action or not next_state:
        return None
    try:
        reward = float(record.get("reward", 0.0))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(reward):
        return None
    # Keep every step from an episode in one split to prevent trajectory leakage.
    external_id = clean_text(record.get("episode_id", record.get("id", "")))
    canonical = f"{state}\n{action}\n{next_state}\n{reward}"
    content_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    source_id = str(source.get("id", f"source_{source_index}"))
    group_id = external_id or content_hash
    vitals = record.get("vitals", {})
    if not isinstance(vitals, dict):
        vitals = {}
    return {
        "schema_version": 1,
        "kind": "transition",
        "stage": "stage3",
        "language": clean_text(record.get("language", source.get("language", "eng_Latn"))),
        "source_id": source_id,
        "group_id": f"{source_id}:{group_id}",
        "split": stable_split(f"{source_id}:{group_id}", seed),
        "content_hash": content_hash,
        "state": state,
        "action": action,
        "next_state": next_state,
        "reward": reward,
        "vitals": {
            key: float(vitals[key])
            for key in ("glucose", "oxygen", "water")
            if key in vitals and _is_number(vitals[key])
        },
        "metadata": {
            k: record[k]
            for k in ("environment", "episode_id", "step", "synthetic", "simulator")
            if k in record
        },
    }


def _is_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def normalize(manifest_path: Path, output_dir: Path, seed: int = 42) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sources = manifest.get("sources")
    if not isinstance(sources, list):
        raise ValueError("manifest must contain a 'sources' list")
    if not sources:
        raise ValueError("manifest has no sources configured; add local corpus paths first")

    output_dir.mkdir(parents=True, exist_ok=True)
    temp_paths: dict[str, Path] = {}
    handles: dict[str, Any] = {}
    counts: dict[str, dict[str, int]] = {}
    dedupe: set[tuple[str, str]] = set()
    rejected = 0
    accepted = 0
    try:
        for stage in sorted(STAGES):
            tmp = output_dir / f".{stage}.jsonl.tmp"
            temp_paths[stage] = tmp
            handles[stage] = tmp.open("w", encoding="utf-8")
            counts[stage] = {"records": 0, "duplicates": 0, "rejected": 0}

        for source_index, source in enumerate(sources):
            if not isinstance(source, dict):
                raise ValueError(f"sources[{source_index}] must be an object")
            stage = str(source.get("stage", ""))
            if stage not in STAGES:
                raise ValueError(f"sources[{source_index}].stage must be one of {sorted(STAGES)}")
            fmt = str(source.get("format", "jsonl"))
            path = Path(str(source.get("path", "")))
            if not path.is_absolute():
                path = (manifest_path.parent / path).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"source {source.get('id', source_index)} missing: {path}")
            kind = str(source.get("kind", "prose"))
            for row_index, record in enumerate(read_records(path, fmt)):
                if kind == "simulated_transition":
                    normalized = normalize_transition_record(record, source, source_index, row_index, seed)
                else:
                    normalized = normalize_text_record(record, source, source_index, row_index, seed)
                if normalized is None:
                    rejected += 1
                    counts[stage]["rejected"] += 1
                    continue
                key = (stage, normalized["content_hash"])
                if key in dedupe:
                    counts[stage]["duplicates"] += 1
                    continue
                dedupe.add(key)
                handles[stage].write(json.dumps(normalized, ensure_ascii=False, separators=(",", ":")) + "\n")
                accepted += 1
                counts[stage]["records"] += 1
    except Exception:
        for handle in handles.values():
            handle.close()
        for tmp in temp_paths.values():
            tmp.unlink(missing_ok=True)
        raise
    else:
        for handle in handles.values():
            handle.close()
        for stage, tmp in temp_paths.items():
            final = output_dir / f"{stage}.jsonl"
            if counts[stage]["records"]:
                tmp.replace(final)
            else:
                tmp.unlink(missing_ok=True)
                final.unlink(missing_ok=True)

    report = {
        "schema_version": 1,
        "seed": seed,
        "manifest": str(manifest_path),
        "accepted_records": accepted,
        "rejected_records": rejected,
        "stages": counts,
        "split_policy": "stable group hash: 90% train / 5% validation / 5% test",
    }
    (output_dir / "prepare_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def sonar_encode_batch(
    texts: list[str],
    bridge_url: str,
    source_lang: str = "eng_Latn",
    timeout_s: float = 120.0,
) -> np.ndarray:
    payload = json.dumps({"texts": texts, "source_lang": source_lang}, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{bridge_url.rstrip('/')}/encode", data=payload,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as response:
        data = json.loads(response.read().decode("utf-8"))
    if "embeddings" not in data:
        raise RuntimeError(f"SONAR encode error: {data.get('error', data)}")
    result = np.asarray(data["embeddings"], dtype=np.float32)
    if result.shape != (len(texts), 1024):
        raise ValueError(f"SONAR returned unexpected embedding shape {result.shape}")
    # Keep raw SONAR outputs. Meta LCM/Mimir applies its fitted robust
    # center/scale normalizer; do not silently substitute unit-length vectors.
    return result


def encode_shards(
    input_dir: Path,
    output_dir: Path,
    bridge_url: str = "http://127.0.0.1:8771",
    batch_size: int = 16,
    shard_size: int = 2048,
) -> dict[str, Any]:
    """Encode adjacent language sentences + stage-3 causal transitions.

    Writes bounded NPZ shards so large corpora never need to fit in RAM. Each
    shard has input/action/target vectors (all 1024-d), reward, and kind mask.
    For language rows, input=previous sentence, target=next sentence, action=0.
    For transitions, input=state, action=action, target=next_state.
    """
    if batch_size < 1 or shard_size < 1:
        raise ValueError("batch_size and shard_size must be positive")
    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"encoder": "SONAR text_sonar_basic_encoder", "dim": 1024, "stages": {}}

    for stage in sorted(STAGES):
        source_path = input_dir / f"{stage}.jsonl"
        if not source_path.exists():
            continue
        stage_counts = {"train": 0, "validation": 0, "test": 0}
        shard_idx = {split: 0 for split in stage_counts}
        buffers: dict[str, list[dict[str, Any]]] = {split: [] for split in stage_counts}

        def flush(split: str) -> None:
            rows = buffers[split]
            if not rows:
                return
            n = len(rows)
            vec = np.empty((n, 3, 1024), dtype=np.float32)
            # Keep each SONAR request <= batch_size*3 (the server caps at 64)
            # and never encode a Tamil/source-language row with English rules.
            by_language: dict[str, list[int]] = {}
            for row_idx, row in enumerate(rows):
                language = str(row.get("language", "eng_Latn"))
                if language in {"", "und"}:
                    language = "eng_Latn"
                by_language.setdefault(language, []).append(row_idx)
            for language, indexes in by_language.items():
                for offset in range(0, len(indexes), batch_size):
                    chosen = indexes[offset:offset + batch_size]
                    texts = [
                        text
                        for idx in chosen
                        for text in (rows[idx]["input_text"], rows[idx]["action_text"], rows[idx]["target_text"])
                    ]
                    encoded = sonar_encode_batch(texts, bridge_url, source_lang=language)
                    vec[chosen] = encoded.reshape(len(chosen), 3, 1024)
            index = shard_idx[split]
            out_file = output_dir / f"{stage}_{split}_{index:05d}.npz"
            norms = np.linalg.norm(vec, axis=2, keepdims=True)
            unit_vec = vec / np.maximum(norms, 1e-12)
            np.savez_compressed(
                out_file,
                # Raw SONAR vectors are the compatibility path for pretrained
                # Meta LCM/Mimir and its fitted robust SonarNormalizer.
                input=vec[:, 0], action=vec[:, 1], target=vec[:, 2],
                # Unit vectors remain available for the custom MUTHU cosine-space
                # runtime specified by the new blueprint.
                input_unit=unit_vec[:, 0], action_unit=unit_vec[:, 1], target_unit=unit_vec[:, 2],
                reward=np.asarray([r["reward"] for r in rows], dtype=np.float32),
                is_transition=np.asarray([r["kind"] == "transition" for r in rows], dtype=np.bool_),
                vitals=np.asarray([r["vitals"] for r in rows], dtype=np.float32).reshape(n, 3),
            )
            with (output_dir / f"{stage}_{split}_{index:05d}.jsonl").open("w", encoding="utf-8") as meta:
                for row in rows:
                    metadata = {k: row[k] for k in ("source_id", "group_id", "content_hash", "kind")}
                    metadata["language"] = row.get("language", "eng_Latn")
                    metadata["position"] = int(row.get("position", 0))
                    metadata["split"] = split
                    metadata["synthetic"] = bool(row.get("metadata", {}).get("synthetic", False))
                    metadata["input_text"] = row["input_text"]
                    metadata["target_text"] = row["target_text"]
                    # Preserve attribution/license metadata alongside embeddings
                    # so a Kaggle upload does not sever source provenance.
                    metadata["source_metadata"] = row.get("metadata", {})
                    meta.write(json.dumps(metadata, ensure_ascii=False) + "\n")
            stage_counts[split] += n
            shard_idx[split] += 1
            buffers[split] = []

        pending_text: dict[str, list[dict[str, Any]]] = {split: [] for split in stage_counts}
        for record in iter_jsonl(source_path):
            split = record["split"]
            if split not in stage_counts:
                raise ValueError(f"bad split {split!r} in {source_path}")
            if record["kind"] == "transition":
                samples = [{
                    "input_text": record["state"],
                    "action_text": record["action"],
                    "target_text": record["next_state"],
                    "kind": "transition",
                    "position": int(record.get("metadata", {}).get("step", 0)),
                    "reward": float(record["reward"]),
                    "vitals": [
                        float(record.get("vitals", {}).get("glucose", 0.0)),
                        float(record.get("vitals", {}).get("oxygen", 0.0)),
                        float(record.get("vitals", {}).get("water", 0.0)),
                    ],
                    "source_id": record["source_id"],
                    "group_id": record["group_id"],
                    "content_hash": record["content_hash"],
                    "language": record.get("language", "eng_Latn"),
                    "metadata": record.get("metadata", {}),
                }]
            else:
                sentences = record["sentences"]
                samples = []
                for idx, target in enumerate(sentences):
                    prev = sentences[idx - 1] if idx else (record.get("title") or target)
                    samples.append({
                        "input_text": prev,
                        "action_text": "",
                        "target_text": target,
                        "kind": "text",
                        "position": idx,
                        "reward": 0.0,
                        "vitals": [0.0, 0.0, 0.0],
                        "source_id": record["source_id"],
                        "group_id": record["group_id"],
                        "content_hash": record["content_hash"],
                        "language": record.get("language", "eng_Latn"),
                        "metadata": record.get("metadata", {}),
                    })
            for sample in samples:
                pending_text[split].append(sample)
                if len(pending_text[split]) >= batch_size:
                    buffers[split].extend(pending_text[split])
                    pending_text[split] = []
                    if len(buffers[split]) >= shard_size:
                        # Keep shard size independent of encode batch size.
                        spill = buffers[split][:shard_size]
                        buffers[split] = buffers[split][shard_size:]
                        pending_text[split].extend([])
                        # Encode this full shard directly; `flush` handles whole buffer.
                        old = buffers[split]
                        buffers[split] = spill
                        flush(split)
                        buffers[split] = old
        for split in stage_counts:
            if pending_text[split]:
                buffers[split].extend(pending_text[split])
            flush(split)
        report["stages"][stage] = {"samples": stage_counts, "shards": shard_idx}

    (output_dir / "encode_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p_norm = sub.add_parser("normalize", help="normalize local raw corpora")
    p_norm.add_argument("--manifest", type=Path, default=ROOT / "data/sources.json")
    p_norm.add_argument("--output-dir", type=Path, default=ROOT / "data/processed")
    p_norm.add_argument("--seed", type=int, default=42)
    p_encode = sub.add_parser("encode", help="encode normalized records into SONAR shards")
    p_encode.add_argument("--input-dir", type=Path, default=ROOT / "data/processed")
    p_encode.add_argument("--output-dir", type=Path, default=ROOT / "data/encoded")
    p_encode.add_argument("--bridge-url", default="http://127.0.0.1:8771")
    p_encode.add_argument("--batch-size", type=int, default=16)
    p_encode.add_argument("--shard-size", type=int, default=2048)
    args = parser.parse_args(argv)

    try:
        if args.command == "normalize":
            report = normalize(args.manifest, args.output_dir, args.seed)
        else:
            report = encode_shards(args.input_dir, args.output_dir, args.bridge_url, args.batch_size, args.shard_size)
    except (OSError, ValueError, RuntimeError, urllib.error.URLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
