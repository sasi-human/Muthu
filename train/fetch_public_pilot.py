"""Fetch a small, attributed public-data pilot (no HF token or paid API).

Sources:
- English Wikipedia snapshot dataset NeuML/wikipedia-20260401, CC BY-SA 3.0
  and GFDL (sample fetched via the public HF dataset viewer API).
- Stack Overflow public API posts, with each question/answer's owner, canonical
  links, and content_license retained for CC BY-SA attribution.
- A small explicitly synthetic Stage-3 abstract-transition corpus.

This is pipeline validation data, NOT sufficient to pretrain the 2.5B model.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
WIKI_DATASET = "NeuML/wikipedia-20260401"
WIKI_DATASET_URL = f"https://huggingface.co/datasets/{WIKI_DATASET}"
WIKI_LICENSE = "CC BY-SA 3.0; GNU Free Documentation License (GFDL)"
STACK_API = "https://api.stackexchange.com/2.3"
STACK_LICENSE = "Per-post content_license from Stack Exchange API (expected CC BY-SA 4.0)"
USER_AGENT = "MUTHU-public-data-pilot/1.0 (attribution-preserving research prototype)"


def _get_json(url: str, timeout: float = 90.0) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _fetch_wikipedia(max_records: int, seed: int) -> tuple[list[dict], str]:
    info = _get_json(f"https://huggingface.co/api/datasets/{WIKI_DATASET}")
    revision = str(info.get("sha", "main"))
    rng = random.Random(seed)
    # Dataset Viewer exposes ~1.01M rows. Fetch 100-row blocks at seeded offsets
    # rather than taking only the first alphabetical pages. Keep the download
    # bounded to the requested pilot size.
    max_offset = 1_010_000 - 100
    starts = list(range(0, max_offset + 1, 100))
    rng.shuffle(starts)
    rows_by_id: dict[str, dict] = {}
    for offset in starts:
        query = urllib.parse.urlencode({
            "dataset": WIKI_DATASET,
            "config": "default",
            "split": "train",
            "offset": offset,
            "length": 100,
            "revision": revision,
        })
        data = _get_json(f"https://datasets-server.huggingface.co/rows?{query}")
        for wrapped in data.get("rows", []):
            row = wrapped.get("row", {})
            text = str(row.get("text", "")).strip()
            if len(text) < 200:
                continue
            row_id = str(row.get("id", ""))
            if not row_id or row_id in rows_by_id:
                continue
            row["language"] = "eng_Latn"
            row["dataset_id"] = WIKI_DATASET
            row["dataset_revision"] = revision
            row["content_license"] = WIKI_LICENSE
            rows_by_id[row_id] = row
            if len(rows_by_id) >= max_records:
                return list(rows_by_id.values()), revision
        time.sleep(0.05)
    return list(rows_by_id.values()), revision


def _stack_request(path: str, params: dict) -> dict:
    query = urllib.parse.urlencode({**params, "site": "stackoverflow"})
    data = _get_json(f"{STACK_API}/{path}?{query}")
    backoff = data.get("backoff")
    if backoff:
        time.sleep(min(float(backoff), 30.0))
    return data


def _fetch_stackoverflow(max_records: int) -> list[dict]:
    records: list[dict] = []
    page = 1
    while len(records) < max_records:
        page_data = _stack_request(
            "questions",
            {
                "tagged": "python",
                "sort": "votes",
                "order": "desc",
                "pagesize": 100,
                "page": page,
                "filter": "withbody",
            },
        )
        questions = page_data.get("items", [])
        if not questions:
            break
        accepted = [q for q in questions if q.get("accepted_answer_id")]
        if not accepted:
            page += 1
            continue
        answers_by_id: dict[int, dict] = {}
        ids = [str(q["accepted_answer_id"]) for q in accepted]
        for start in range(0, len(ids), 100):
            answer_data = _stack_request(
                f"answers/{';'.join(ids[start:start + 100])}",
                {"filter": "withbody", "pagesize": 100},
            )
            for answer in answer_data.get("items", []):
                answers_by_id[int(answer["answer_id"])] = answer
        for q in accepted:
            answer_id = int(q["accepted_answer_id"])
            answer = answers_by_id.get(answer_id)
            if answer is None:
                continue
            q_owner = q.get("owner") or {}
            a_owner = answer.get("owner") or {}
            q_license = str(q.get("content_license", ""))
            a_license = str(answer.get("content_license", ""))
            if not q_license.lower().startswith("cc by-sa") or not a_license.lower().startswith("cc by-sa"):
                continue
            records.append({
                "id": str(q["question_id"]),
                "question_id": int(q["question_id"]),
                "answer_id": answer_id,
                "title": q.get("title", ""),
                "instruction": q.get("body", ""),
                "output": answer.get("body", ""),
                "url": q.get("link", f"https://stackoverflow.com/questions/{q['question_id']}"),
                "answer_url": f"https://stackoverflow.com/a/{answer_id}",
                "question_author": q_owner.get("display_name", "unknown"),
                "question_author_url": q_owner.get("link", ""),
                "answer_author": a_owner.get("display_name", "unknown"),
                "answer_author_url": a_owner.get("link", ""),
                "score": int(q.get("score", 0)),
                "tags": q.get("tags", []),
                "creation_date": q.get("creation_date"),
                "content_license": q.get("content_license", answer.get("content_license", "unknown")),
                "answer_content_license": answer.get("content_license", "unknown"),
                "language": "eng_Latn",
            })
            if len(records) >= max_records:
                return records[:max_records]
        if not page_data.get("has_more"):
            break
        page += 1
        time.sleep(0.1)
    return records[:max_records]


def _write_manifest_and_provenance(
    wiki_revision: str,
    wiki_count: int,
    stack_count: int,
    synthetic_count: int,
    seed: int,
) -> None:
    manifest = {
        "schema_version": 1,
        "sources": [
            {
                "id": "wikipedia_english_pilot",
                "path": "raw/wiki_pilot.jsonl",
                "format": "jsonl",
                "stage": "stage1",
                "kind": "prose",
                "language": "eng_Latn",
                "min_chars": 200,
                "preserve_code": False,
            },
            {
                "id": "stackoverflow_python_pilot",
                "path": "raw/stackoverflow_python_pilot.jsonl",
                "format": "jsonl",
                "stage": "stage2",
                "kind": "stackoverflow",
                "language": "eng_Latn",
                "min_chars": 80,
                "preserve_code": True,
            },
            {
                "id": "synthetic_homeostasis_v1",
                "path": "raw/simulated_transitions.jsonl",
                "format": "jsonl",
                "stage": "stage3",
                "kind": "simulated_transition",
                "language": "eng_Latn",
            },
        ],
    }
    (DATA_DIR / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    now = datetime.now(timezone.utc).isoformat()
    provenance = {
        "schema_version": 1,
        "generated_at_utc": now,
        "split_policy_seed": seed,
        "sources": [
            {
                "source_id": "wikipedia_english_pilot",
                "dataset": WIKI_DATASET,
                "dataset_url": WIKI_DATASET_URL,
                "upstream_snapshot": "English Wikipedia dump 2026-04-01 (dataset card)",
                "revision": wiki_revision,
                "license": WIKI_LICENSE,
                "attribution": "Wikipedia contributors; dataset prepared by NeuML. Preserve source page URLs from each row.",
                "download_method": "public Hugging Face Dataset Viewer rows API; bounded sample",
                "records_downloaded": wiki_count,
            },
            {
                "source_id": "stackoverflow_python_pilot",
                "dataset": "Stack Overflow public API (tag=python, accepted answers, highest score first)",
                "dataset_url": "https://api.stackexchange.com/2.3/",
                "license": STACK_LICENSE,
                "attribution": "Per-record question/answer author names and URLs plus canonical question/answer links are retained in the source JSONL.",
                "download_method": "unauthenticated public API; no API key; respects API backoff",
                "records_downloaded": stack_count,
                "note": "Check content_license per record; exclude any row not bearing an approved license before redistribution.",
            },
            {
                "source_id": "synthetic_homeostasis_v1",
                "dataset": "MUTHU abstract simulator",
                "license": "project-generated synthetic data",
                "attribution": "Not real-world/medical data; not valid as an evaluation benchmark.",
                "records_downloaded": synthetic_count,
            },
        ],
    }
    (DATA_DIR / "provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wiki-records", type=int, default=500)
    parser.add_argument("--stackoverflow-records", type=int, default=100)
    parser.add_argument("--synthetic-episodes", type=int, default=128)
    parser.add_argument("--synthetic-steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if min(args.wiki_records, args.stackoverflow_records, args.synthetic_episodes, args.synthetic_steps) < 1:
        parser.error("record, episode, and step limits must all be positive")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Fetching up to {args.wiki_records} Wikipedia rows (no token)...", flush=True)
    wiki_rows, wiki_revision = _fetch_wikipedia(args.wiki_records, args.seed)
    if not wiki_rows:
        raise RuntimeError("Wikipedia Viewer returned no usable rows")
    _write_jsonl(RAW_DIR / "wiki_pilot.jsonl", wiki_rows)

    print(f"Fetching up to {args.stackoverflow_records} accepted Stack Overflow Python Q&As (no key)...", flush=True)
    stack_rows = _fetch_stackoverflow(args.stackoverflow_records)
    if not stack_rows:
        raise RuntimeError("Stack Overflow API returned no accepted-answer rows")
    # The source records preserve authors, post URLs, and per-post content licenses.
    _write_jsonl(RAW_DIR / "stackoverflow_python_pilot.jsonl", stack_rows)

    from muthu.train.generate_simulated_data import generate
    synthetic_count = generate(
        RAW_DIR / "simulated_transitions.jsonl",
        episodes=args.synthetic_episodes,
        steps=args.synthetic_steps,
        seed=args.seed,
    )
    _write_manifest_and_provenance(wiki_revision, len(wiki_rows), len(stack_rows), synthetic_count, args.seed)
    print(json.dumps({
        "wikipedia_rows": len(wiki_rows),
        "stackoverflow_qas": len(stack_rows),
        "synthetic_transitions": synthetic_count,
        "wiki_revision": wiki_revision,
        "raw_dir": str(RAW_DIR),
        "manifest": str(DATA_DIR / "sources.json"),
        "provenance": str(DATA_DIR / "provenance.json"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
