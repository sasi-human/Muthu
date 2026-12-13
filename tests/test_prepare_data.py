import json
import tempfile
import unittest
from pathlib import Path
import zipfile
from unittest.mock import patch

import numpy as np

from muthu.train.export_mimir_parquet import iter_stage2_examples
from muthu.train.generate_simulated_data import generate
from muthu.train.package_kaggle_data import package
from muthu.train.prepare_data import encode_shards, normalize


class TestDataNormalization(unittest.TestCase):
    def test_curriculum_normalization_dedup_and_group_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "wiki.jsonl").write_text(
                "\n".join([
                    json.dumps({"id": "article-1", "title": "Homeostasis", "text": "Energy is regulated. Water is also regulated."}),
                    json.dumps({"id": "article-1", "title": "Homeostasis", "text": "Energy is regulated. Water is also regulated."}),
                ]) + "\n",
                encoding="utf-8",
            )
            (root / "forum.jsonl").write_text(
                json.dumps({"id": "post-1", "body": "Use this approach.\n```python\nprint('kept')\n```\nThen verify the result."}) + "\n",
                encoding="utf-8",
            )
            sim_rows = [
                {
                    "id": "ep-1-0", "episode_id": "ep-1", "step": 0,
                    "state": "glucose=4", "action": "eat", "next_state": "glucose=5",
                    "reward": 1.0, "vitals": {"glucose": 5, "oxygen": 0.9, "water": 0.7},
                },
                {
                    "id": "ep-1-1", "episode_id": "ep-1", "step": 1,
                    "state": "glucose=5", "action": "rest", "next_state": "glucose=4.9",
                    "reward": 0.1, "vitals": {"glucose": 4.9, "oxygen": 0.9, "water": 0.69},
                },
            ]
            (root / "sim.jsonl").write_text(
                "\n".join(json.dumps(row) for row in sim_rows) + "\n", encoding="utf-8"
            )
            manifest = {
                "sources": [
                    {"id": "wiki", "path": "wiki.jsonl", "format": "jsonl", "stage": "stage1", "kind": "prose"},
                    {"id": "forum", "path": "forum.jsonl", "format": "jsonl", "stage": "stage2", "kind": "stackoverflow"},
                    {"id": "sim", "path": "sim.jsonl", "format": "jsonl", "stage": "stage3", "kind": "simulated_transition"},
                ]
            }
            manifest_path = root / "sources.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            out = root / "processed"

            report = normalize(manifest_path, out, seed=7)

            self.assertEqual(report["accepted_records"], 4)
            self.assertEqual(report["stages"]["stage1"]["duplicates"], 1)
            stage1 = json.loads((out / "stage1.jsonl").read_text().splitlines()[0])
            self.assertEqual(stage1["stage"], "stage1")
            self.assertIn(stage1["split"], {"train", "validation", "test"})
            stage2 = json.loads((out / "stage2.jsonl").read_text().splitlines()[0])
            self.assertIn("print('kept')", stage2["code_blocks"])
            self.assertNotIn("print('kept')", stage2["text"])
            stage3_rows = [json.loads(line) for line in (out / "stage3.jsonl").read_text().splitlines()]
            self.assertEqual(len(stage3_rows), 2)
            self.assertEqual(stage3_rows[0]["kind"], "transition")
            self.assertEqual(stage3_rows[0]["vitals"]["oxygen"], 0.9)
            self.assertEqual(stage3_rows[0]["group_id"], stage3_rows[1]["group_id"])
            self.assertEqual(stage3_rows[0]["split"], stage3_rows[1]["split"])

    def test_empty_manifest_fails_explicitly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "sources.json"
            manifest.write_text('{"sources": []}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no sources configured"):
                normalize(manifest, root / "processed")

    def test_group_level_split_is_deterministic(self) -> None:
        from muthu.train.prepare_data import stable_split

        self.assertEqual(stable_split("group-a", seed=42), stable_split("group-a", seed=42))
        splits = {stable_split(f"group-{i}", seed=42) for i in range(500)}
        self.assertEqual(splits, {"train", "validation", "test"})


class TestMimirParquetExport(unittest.TestCase):
    def test_parquet_writer_uses_meta_lcm_schema(self) -> None:
        import importlib.util
        if not importlib.util.find_spec("pyarrow"):
            self.skipTest("pyarrow optional dependency is not installed")
        import pyarrow.parquet as pq
        from muthu.train.export_mimir_parquet import export_mimir_parquet

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sentences = ["User turn.", "Question?", "Assistant turn.", "Answer."]
            target = np.zeros((4, 1024), dtype=np.float32)
            for i in range(4):
                target[i, i] = 0.1 * (i + 1)
            np.savez_compressed(root / "stage2_train_00000.npz", target=target)
            rows = [{
                "kind": "text", "group_id": "so:1", "source_id": "so",
                "position": i, "split": "train", "target_text": sentence,
                "source_metadata": {"answer_author": "Bob", "content_license": "CC BY-SA 4.0"},
            } for i, sentence in enumerate(sentences)]
            (root / "stage2_train_00000.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
            )
            out = root / "parquet"
            report = export_mimir_parquet(root, out)
            parquet_path = out / "split=train" / "part-00000.parquet"
            table = pq.read_table(parquet_path)
            self.assertEqual(report["examples_by_split"]["train"], 1)
            self.assertEqual(table.column_names, [
                "prompt_sentences_sonar_emb", "prompt_sentences",
                "text_sentences_sonar_emb", "text_sentences", "split",
            ])
            self.assertEqual(table["prompt_sentences"][0].as_py(), sentences[:2])
            self.assertEqual(table["text_sentences"][0].as_py(), sentences[3:])
            self.assertTrue((out / "muthu_finetuning_data.yaml").is_file())

    def test_instruction_group_reassembles_prompt_and_target_sequences(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sentences = ["User turn.", "What is a concept?", "Assistant turn.", "A sentence-level meaning." ]
            target = np.zeros((len(sentences), 1024), dtype=np.float32)
            for i in range(len(sentences)):
                target[i, i] = 0.25 + i
            np.savez_compressed(
                root / "stage2_train_00000.npz",
                input=np.zeros_like(target), action=np.zeros_like(target), target=target,
                input_unit=np.zeros_like(target), action_unit=np.zeros_like(target), target_unit=target,
            )
            sidecars = []
            for i, sentence in enumerate(sentences):
                sidecars.append({
                    "kind": "text", "split": "train", "group_id": "so:1",
                    "source_id": "stackoverflow", "position": i, "target_text": sentence,
                    "source_metadata": {
                        "question_author": "Alice", "answer_author": "Bob",
                        "url": "https://stackoverflow.com/questions/1",
                        "content_license": "CC BY-SA 4.0",
                    },
                })
            (root / "stage2_train_00000.jsonl").write_text(
                "\n".join(json.dumps(x) for x in sidecars) + "\n", encoding="utf-8"
            )

            rows = list(iter_stage2_examples(root))

            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["prompt_sentences"], sentences[:2])
            self.assertEqual(rows[0]["text_sentences"], sentences[3:])
            self.assertEqual(len(rows[0]["prompt_sentences_sonar_emb"]), 2)
            self.assertEqual(len(rows[0]["text_sentences_sonar_emb"]), 1)
            self.assertEqual(rows[0]["attribution"]["answer_author"], "Bob")


class TestKaggleDataPackaging(unittest.TestCase):
    def test_bundle_includes_shards_attribution_and_hash_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            encoded = root / "encoded"
            encoded.mkdir()
            np.savez_compressed(
                encoded / "stage1_train_00000.npz",
                input=np.zeros((1, 1024), dtype=np.float32),
                input_unit=np.zeros((1, 1024), dtype=np.float32),
            )
            (encoded / "stage1_train_00000.jsonl").write_text(
                json.dumps({
                    "source_id": "so", "source_metadata": {
                        "question_author": "A", "answer_author": "B",
                        "url": "https://stackoverflow.com/questions/1",
                        "content_license": "CC BY-SA 4.0",
                    }
                }) + "\n",
                encoding="utf-8",
            )
            (root / "sources.json").write_text('{"sources": []}', encoding="utf-8")
            (root / "provenance.json").write_text('{"sources": []}', encoding="utf-8")
            output = root / "bundle.zip"

            result = package(encoded, output, data_dir=root)

            self.assertTrue(output.is_file())
            self.assertEqual(result["shard_count"], 1)
            with zipfile.ZipFile(output) as archive:
                names = set(archive.namelist())
                self.assertIn("encoded/stage1_train_00000.npz", names)
                self.assertIn("encoded/stage1_train_00000.jsonl", names)
                manifest = json.loads(archive.read("bundle_manifest.json"))
                sidecar = archive.read("encoded/stage1_train_00000.jsonl").decode()
                self.assertFalse(manifest["contains_full_raw_corpus"])
                self.assertTrue(manifest["contains_training_text_fragments"])
                self.assertIn("CC BY-SA 4.0", sidecar)
                self.assertIn("KAGGLE_README.md", names)
                self.assertIn("reports/mimir_instruct_model_card.yaml", names)


class TestStackExchangeAttribution(unittest.TestCase):
    def test_question_answer_and_code_are_preserved_with_attribution(self) -> None:
        from muthu.train.prepare_data import normalize_text_record

        raw = {
            "id": "42",
            "question_id": 42,
            "answer_id": 43,
            "title": "How do I print?",
            "instruction": "<p>How can I print this?</p><pre><code>print(&amp;quot;hello&amp;quot;)</code></pre>",
            "output": "<p>Use print:</p><pre><code>print('hello')</code></pre>",
            "url": "https://stackoverflow.com/questions/42",
            "answer_url": "https://stackoverflow.com/a/43",
            "question_author": "Question Author",
            "answer_author": "Answer Author",
            "content_license": "CC BY-SA 4.0",
            "answer_content_license": "CC BY-SA 4.0",
        }
        normalized = normalize_text_record(
            raw,
            {"id": "so", "stage": "stage2", "kind": "stackoverflow", "preserve_code": True, "min_chars": 1},
            source_index=0,
            row_index=0,
            seed=42,
        )
        self.assertIsNotNone(normalized)
        assert normalized is not None
        self.assertIn("User turn.", normalized["text"])
        self.assertIn("Assistant turn.", normalized["text"])
        self.assertNotIn("print('hello')", normalized["text"])
        self.assertGreaterEqual(len(normalized["code_blocks"]), 1)
        meta = normalized["metadata"]
        self.assertGreaterEqual(len(meta["code_blocks"]), 1)
        self.assertEqual(meta["question_author"], "Question Author")
        self.assertEqual(meta["answer_author"], "Answer Author")
        self.assertEqual(meta["url"], raw["url"])
        self.assertEqual(meta["answer_url"], raw["answer_url"])
        self.assertEqual(meta["answer_content_license"], "CC BY-SA 4.0")


class TestSyntheticStage3Generator(unittest.TestCase):
    def test_seeded_generator_is_reproducible_and_schema_valid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            one = Path(tmp) / "one.jsonl"
            two = Path(tmp) / "two.jsonl"
            self.assertEqual(generate(one, episodes=3, steps=4, seed=9), 12)
            self.assertEqual(generate(two, episodes=3, steps=4, seed=9), 12)
            self.assertEqual(one.read_bytes(), two.read_bytes())
            rows = [json.loads(line) for line in one.read_text().splitlines()]
            self.assertEqual(len(rows), 12)
            for row in rows:
                self.assertTrue(row["synthetic"])
                self.assertTrue(row["episode_id"].startswith("synthetic-homeostasis-"))
                self.assertIn(row["action"], {"rest", "hydrate", "replenish_energy", "breathe", "exercise"})
                self.assertTrue(0.0 <= row["vitals"]["glucose"] <= 1.0)


class TestShardEncoding(unittest.TestCase):
    def test_bounded_shards_encode_text_and_transitions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_dir = root / "processed"
            output_dir = root / "encoded"
            input_dir.mkdir()
            rows = [
                {
                    "kind": "text", "split": "train", "language": "tam_Taml",
                    "sentences": ["first sentence", "second sentence"],
                    "title": "title", "source_id": "wiki", "group_id": "wiki:1", "content_hash": "a",
                },
                {
                    "kind": "text", "split": "train", "language": "eng_Latn",
                    "sentences": ["User turn.", "Question here.", "Assistant turn.", "Answer here."],
                    "title": "", "source_id": "so", "group_id": "so:1", "content_hash": "so-hash",
                    "metadata": {
                        "question_author": "Alice", "answer_author": "Bob",
                        "url": "https://stackoverflow.com/questions/1",
                        "answer_url": "https://stackoverflow.com/a/2",
                        "content_license": "CC BY-SA 4.0",
                    },
                },
                {
                    "kind": "transition", "split": "train", "state": "state", "action": "act",
                    "next_state": "next", "reward": 1.0,
                    "vitals": {"glucose": 1.0, "oxygen": 0.8, "water": 0.6},
                    "source_id": "sim", "group_id": "sim:1", "content_hash": "b",
                },
            ]
            (input_dir / "stage1.jsonl").write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
            (input_dir / "stage2.jsonl").write_text(json.dumps(rows[1]) + "\n", encoding="utf-8")
            (input_dir / "stage3.jsonl").write_text(json.dumps(rows[2]) + "\n", encoding="utf-8")

            encode_languages = []

            def fake_encode(texts, bridge_url, source_lang="eng_Latn", timeout_s=120.0):
                encode_languages.append(source_lang)
                # Make each input distinct and normalized for predictable shard output.
                arr = np.zeros((len(texts), 1024), dtype=np.float32)
                for i, text in enumerate(texts):
                    arr[i, hash(text) % 1024] = 2.0
                return arr

            with patch("muthu.train.prepare_data.sonar_encode_batch", side_effect=fake_encode):
                report = encode_shards(input_dir, output_dir, batch_size=1, shard_size=2)

            self.assertEqual(report["stages"]["stage1"]["samples"]["train"], 2)
            self.assertIn("tam_Taml", encode_languages)
            self.assertEqual(report["stages"]["stage3"]["samples"]["train"], 1)
            stage1_files = sorted(output_dir.glob("stage1_train_*.npz"))
            self.assertTrue(stage1_files)
            with np.load(stage1_files[0]) as data:
                self.assertEqual(data["input"].shape[1:], (1024,))
                self.assertEqual(data["target"].shape[1:], (1024,))
                self.assertAlmostEqual(float(np.linalg.norm(data["input"][0])), 2.0, places=5)
                self.assertAlmostEqual(float(np.linalg.norm(data["input_unit"][0])), 1.0, places=5)
                self.assertFalse(bool(data["is_transition"][0]))
            stage2_meta = json.loads((output_dir / "stage2_train_00000.jsonl").read_text().splitlines()[0])
            self.assertEqual(stage2_meta["input_text"], "User turn.")
            self.assertEqual(stage2_meta["source_metadata"]["answer_author"], "Bob")
            self.assertEqual(stage2_meta["source_metadata"]["content_license"], "CC BY-SA 4.0")

            stage3_files = sorted(output_dir.glob("stage3_train_*.npz"))
            with np.load(stage3_files[0]) as data:
                self.assertTrue(bool(data["is_transition"][0]))
                self.assertEqual(float(data["reward"][0]), 1.0)
                self.assertEqual(data["vitals"].shape, (1, 3))


if __name__ == "__main__":
    unittest.main()
