import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from budgetrag.agents.qwen import GenerationResult
from budgetrag.baselines.fixed_rag_jsonl import iter_fixed_rag_results_jsonl
from budgetrag.retrieval.corpus import build_document_record
from scripts import run_fixed_rag_debug_baseline as experiment_module


class SequenceFakeGenerator:
    """无GPU端到端测试使用的Fixed RAG固定输出生成器。"""

    def __init__(self, events: list[str]) -> None:
        self._outputs = iter(
            [
                GenerationResult("answer one", 20, 16),
                GenerationResult("wrong answer", 21, 4),
            ]
        )
        self._context_token_counts = iter([8, 9])
        self.events = events
        self.calls = []

    def count_text_tokens(self, text: str) -> int:
        return next(self._context_token_counts)

    def generate(self, messages, *, max_new_tokens):
        self.events.append("generate")
        self.calls.append((messages, max_new_tokens))
        return next(self._outputs)


class FixedRAGDebugExperimentTest(unittest.TestCase):
    def _build_project(self, root: Path) -> Path:
        raw_root = root / "data/raw/fixed"
        raw_root.mkdir(parents=True)
        parquet_path = raw_root / "train.parquet"
        pq.write_table(
            pa.Table.from_pylist(
                [
                    {
                        "id": "sample-002",
                        "question": "What is the beta answer?",
                        "answer": "gold two",
                        "supporting_facts": {
                            "title": ["Beta Document"],
                            "sent_id": [0],
                        },
                    },
                    {
                        "id": "sample-001",
                        "question": "What is the alpha answer?",
                        "answer": "answer one",
                        "supporting_facts": {
                            "title": ["Alpha Document"],
                            "sent_id": [0],
                        },
                    },
                ]
            ),
            parquet_path,
        )
        parquet_hash = hashlib.sha256(parquet_path.read_bytes()).hexdigest()

        manifest_dir = root / "data/manifests"
        manifest_dir.mkdir(parents=True)
        raw_manifest_path = manifest_dir / "raw.json"
        raw_manifest_path.write_text(
            json.dumps(
                {
                    "storage": {"raw_root": "data/raw/fixed"},
                    "splits": {
                        "train": {
                            "files": [
                                {
                                    "path": "train.parquet",
                                    "size_bytes": parquet_path.stat().st_size,
                                    "sha256": parquet_hash,
                                }
                            ]
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        raw_hash = hashlib.sha256(raw_manifest_path.read_bytes()).hexdigest()

        split_manifest_path = manifest_dir / "splits.json"
        split_manifest_path.write_text(
            json.dumps(
                {
                    "source_manifest_sha256": raw_hash,
                    "splits": {
                        "debug": {"ids": ["sample-001", "sample-002"]}
                    },
                }
            ),
            encoding="utf-8",
        )
        split_hash = hashlib.sha256(split_manifest_path.read_bytes()).hexdigest()

        corpus_dir = root / "data/processed/hotpotqa"
        corpus_dir.mkdir(parents=True)
        corpus_path = corpus_dir / "debug.jsonl"
        corpus_records = [
            {
                "sample_id": "sample-002",
                "documents": [
                    build_document_record(
                        "Beta Document",
                        ["The beta answer is stored in this sentence."],
                    ),
                    build_document_record(
                        "Ocean",
                        ["An ocean is a large body of water."],
                    ),
                ],
            },
            {
                "sample_id": "sample-001",
                "documents": [
                    build_document_record(
                        "Alpha Document",
                        ["The alpha answer is answer one."],
                    ),
                    build_document_record(
                        "Volcano",
                        ["A volcano can erupt."],
                    ),
                ],
            },
        ]
        corpus_path.write_text(
            "".join(
                json.dumps(record, separators=(",", ":")) + "\n"
                for record in corpus_records
            ),
            encoding="utf-8",
        )
        corpus_hash = hashlib.sha256(corpus_path.read_bytes()).hexdigest()
        corpus_manifest_path = manifest_dir / "corpus.json"
        corpus_manifest_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "corpus": {
                        "contains_answer": False,
                        "contains_gold_labels": False,
                    },
                    "sources": {
                        "raw_manifest": "data/manifests/raw.json",
                        "raw_manifest_sha256": raw_hash,
                        "split_manifest": "data/manifests/splits.json",
                        "split_manifest_sha256": split_hash,
                    },
                    "output": {
                        "path": "data/processed/hotpotqa/debug.jsonl",
                        "size_bytes": corpus_path.stat().st_size,
                        "sha256": corpus_hash,
                    },
                }
            ),
            encoding="utf-8",
        )

        config_dir = root / "configs/evaluation"
        config_dir.mkdir(parents=True)
        config_path = config_dir / "fixed_rag.json"
        config_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "run_name": "test_fixed_rag",
                    "status": "development_diagnostic",
                    "dataset": {
                        "raw_manifest": "data/manifests/raw.json",
                        "split_manifest": "data/manifests/splits.json",
                        "corpus_manifest": "data/manifests/corpus.json",
                        "split": "debug",
                        "selection": "first_n",
                        "sample_count": 2,
                    },
                    "retriever": {
                        "name": "bm25",
                        "query_strategy": "original_question",
                        "top_k": 1,
                    },
                    "model": {
                        "model_id": "fake/model",
                        "model_revision": "fixed-revision",
                        "prompt_version": "fixed_rag_qa_v1",
                    },
                    "generation": {"max_new_tokens": 16, "do_sample": False},
                    "output_dir": "outputs/fixed-rag-test",
                }
            ),
            encoding="utf-8",
        )
        return config_path

    def test_runs_in_order_and_loads_gold_only_after_all_generation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config_path = self._build_project(root)
            events: list[str] = []
            generator = SequenceFakeGenerator(events)
            factory_calls = []
            original_gold_loader = experiment_module._load_gold_after_generation

            def factory(**kwargs):
                factory_calls.append(kwargs)
                return generator

            def tracked_gold_loader(sample_ids, train_paths):
                events.append("gold")
                return original_gold_loader(sample_ids, train_paths)

            with patch.object(
                experiment_module,
                "_load_gold_after_generation",
                side_effect=tracked_gold_loader,
            ):
                summary = experiment_module.run_experiment(
                    config_path,
                    project_root=root,
                    generator_factory=factory,
                )

            output_dir = root / "outputs/fixed-rag-test"
            predictions = list(
                iter_fixed_rag_results_jsonl(output_dir / "predictions.jsonl")
            )
            metrics_text = (
                output_dir / "answer_retrieval_metrics.jsonl"
            ).read_text(encoding="utf-8")
            summary_text = (output_dir / "summary.json").read_text(
                encoding="utf-8"
            )

            self.assertEqual(len(factory_calls), 1)
            self.assertEqual(events, ["generate", "generate", "gold"])
            self.assertEqual(len(generator.calls), 2)
            self.assertEqual(
                [result.sample_id for result in predictions],
                ["sample-001", "sample-002"],
            )
            self.assertIn("Title: Alpha Document", generator.calls[0][0][1]["content"])
            self.assertNotIn("Beta Document", generator.calls[0][0][1]["content"])
            self.assertEqual(summary["statistics"]["answer"]["mean_em"], 0.5)
            self.assertEqual(
                summary["statistics"]["retrieval"]["mean_document_recall"],
                1.0,
            )
            self.assertEqual(summary["statistics"]["cost"]["total_search_calls"], 2)
            self.assertEqual(summary["statistics"]["tokens"]["total"], 61)
            self.assertEqual(
                summary["statistics"]["tokens"][
                    "reached_generation_limit_count"
                ],
                1,
            )
            self.assertNotIn("gold two", metrics_text)
            self.assertNotIn("gold two", summary_text)
            self.assertNotIn(
                "gold two",
                (output_dir / "predictions.jsonl").read_text(encoding="utf-8"),
            )

    def test_preflight_does_not_load_gold_model_or_write_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config_path = self._build_project(root)

            with patch.object(
                experiment_module,
                "_load_gold_after_generation",
            ) as gold_loader:
                payload = experiment_module.preflight_experiment(
                    config_path,
                    project_root=root,
                )

            self.assertEqual(payload["sample_count"], 2)
            self.assertEqual(payload["first_sample_id"], "sample-001")
            self.assertEqual(payload["last_sample_id"], "sample-002")
            self.assertEqual(payload["candidate_document_count_min"], 2)
            self.assertEqual(payload["candidate_document_count_max"], 2)
            self.assertEqual(payload["retrieval_preview_count"], 2)
            self.assertEqual(payload["retrieved_document_count_min"], 1)
            self.assertEqual(payload["retrieved_document_count_max"], 1)
            self.assertFalse(payload["gold_loaded_before_generation"])
            gold_loader.assert_not_called()
            self.assertFalse((root / "outputs").exists())

    def test_preflight_builds_bm25_for_every_selected_sample(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config_path = self._build_project(root)
            corpus_path = root / "data/processed/hotpotqa/debug.jsonl"
            records = [
                json.loads(line)
                for line in corpus_path.read_text(encoding="utf-8").splitlines()
            ]
            # Corpus第一行是sample-002；把它的全部索引文本清空，验证预检
            # 不是只检查Split顺序中的第一题sample-001。
            for document in records[0]["documents"]:
                document["index_text"] = ""
            corpus_path.write_text(
                "".join(
                    json.dumps(record, separators=(",", ":")) + "\n"
                    for record in records
                ),
                encoding="utf-8",
            )
            corpus_manifest_path = root / "data/manifests/corpus.json"
            corpus_manifest = json.loads(
                corpus_manifest_path.read_text(encoding="utf-8")
            )
            corpus_manifest["output"]["size_bytes"] = corpus_path.stat().st_size
            corpus_manifest["output"]["sha256"] = hashlib.sha256(
                corpus_path.read_bytes()
            ).hexdigest()
            corpus_manifest_path.write_text(
                json.dumps(corpus_manifest),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ValueError,
                "every document must contain at least one token",
            ):
                experiment_module.preflight_experiment(
                    config_path,
                    project_root=root,
                )
            self.assertFalse((root / "outputs").exists())

    def test_rejects_sampling_config_before_loading_model(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config_path = self._build_project(root)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["generation"]["do_sample"] = True
            config_path.write_text(json.dumps(config), encoding="utf-8")
            factory_calls = []

            with self.assertRaisesRegex(ValueError, "do_sample must be false"):
                experiment_module.run_experiment(
                    config_path,
                    project_root=root,
                    generator_factory=lambda **kwargs: factory_calls.append(kwargs),
                )
            self.assertEqual(factory_calls, [])

    def test_rejects_changed_corpus_before_loading_model(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config_path = self._build_project(root)
            corpus_path = root / "data/processed/hotpotqa/debug.jsonl"
            corpus_path.write_text(
                corpus_path.read_text(encoding="utf-8") + "\n",
                encoding="utf-8",
            )
            factory_calls = []

            with self.assertRaisesRegex(ValueError, "size does not match"):
                experiment_module.run_experiment(
                    config_path,
                    project_root=root,
                    generator_factory=lambda **kwargs: factory_calls.append(kwargs),
                )
            self.assertEqual(factory_calls, [])


if __name__ == "__main__":
    unittest.main()
