import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from budgetrag.agents.qwen import GenerationResult
from budgetrag.baselines.react_jsonl import iter_react_results_jsonl
from budgetrag.retrieval.corpus import build_document_record
from scripts import run_react_debug_baseline as experiment_module


class SequenceFakeGenerator:
    """模拟动态Search→Answer和Invalid Action，并记录Gold时序。"""

    def __init__(self, events: list[str]) -> None:
        alpha_document = build_document_record(
            "Alpha Document",
            ["The alpha answer is answer one."],
        )
        evidence_id = alpha_document["sentences"][0]["evidence_id"]
        self._outputs = iter(
            [
                GenerationResult(
                    '{"action":"search","query":"Alpha Document answer"}',
                    20,
                    5,
                ),
                GenerationResult(
                    json.dumps(
                        {
                            "action": "answer",
                            "answer": "answer one",
                            "evidence": [evidence_id],
                        },
                        separators=(",", ":"),
                    ),
                    30,
                    3,
                ),
                GenerationResult("not JSON", 21, 4),
            ]
        )
        self.events = events
        self.calls = []

    def generate(self, messages, *, max_new_tokens):
        self.events.append("generate")
        self.calls.append((messages, max_new_tokens))
        return next(self._outputs)


class ReActDebugExperimentTest(unittest.TestCase):
    def _build_project(self, root: Path) -> Path:
        """建立两条样本的最小真实Parquet、Manifest和无Gold语料。"""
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
        records = [
            {
                "sample_id": "sample-002",
                "documents": [
                    build_document_record(
                        "Beta Document",
                        ["The beta answer is stored in this sentence."],
                    ),
                    build_document_record("Ocean", ["An ocean contains water."]),
                ],
            },
            {
                "sample_id": "sample-001",
                "documents": [
                    build_document_record(
                        "Alpha Document",
                        ["The alpha answer is answer one."],
                    ),
                    build_document_record("Volcano", ["A volcano can erupt."]),
                ],
            },
        ]
        corpus_path.write_text(
            "".join(
                json.dumps(record, separators=(",", ":")) + "\n"
                for record in records
            ),
            encoding="utf-8",
        )
        corpus_hash = hashlib.sha256(corpus_path.read_bytes()).hexdigest()
        corpus_manifest_path = manifest_dir / "corpus.json"
        corpus_manifest_path.write_text(
            json.dumps(
                {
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
        config_path = config_dir / "react.json"
        config_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "run_name": "test_react",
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
                        "query_strategy": "model_generated_dynamic",
                        "top_k": 1,
                    },
                    "agent": {"max_search_calls": 2, "max_steps": 3},
                    "model": {
                        "model_id": "fake/model",
                        "model_revision": "fixed-revision",
                        "prompt_version": "react_agent_v1",
                    },
                    "generation": {
                        "max_new_tokens": 16,
                        "do_sample": False,
                    },
                    "output_dir": "outputs/react-test",
                }
            ),
            encoding="utf-8",
        )
        return config_path

    def test_preflight_checks_every_input_without_search_gold_model_or_output(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config_path = self._build_project(root)

            with (
                patch.object(
                    experiment_module.QwenGenerator,
                    "from_pretrained",
                ) as model_loader,
                patch.object(
                    experiment_module._data_support,
                    "_load_gold_after_generation",
                ) as gold_loader,
            ):
                payload = experiment_module.preflight_experiment(
                    config_path,
                    project_root=root,
                )

            self.assertEqual(payload["sample_count"], 2)
            self.assertEqual(payload["first_sample_id"], "sample-001")
            self.assertEqual(payload["last_sample_id"], "sample-002")
            self.assertEqual(payload["bm25_index_validation_count"], 2)
            self.assertEqual(payload["initial_prompt_preview_count"], 2)
            self.assertEqual(
                payload["first_prompt_message_roles"],
                ["system", "user"],
            )
            self.assertTrue(payload["first_prompt_has_no_retrieved_evidence"])
            self.assertFalse(payload["retriever_called"])
            self.assertFalse(payload["gold_loaded_before_generation"])
            self.assertFalse(payload["model_loaded"])
            self.assertFalse(payload["output_written"])
            model_loader.assert_not_called()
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
            # Corpus首条是Split顺序第二题，破坏它可证明预检并非只看首题。
            for document in records[0]["documents"]:
                document["index_text"] = ""
            corpus_path.write_text(
                "".join(
                    json.dumps(record, separators=(",", ":")) + "\n"
                    for record in records
                ),
                encoding="utf-8",
            )
            manifest_path = root / "data/manifests/corpus.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["output"]["size_bytes"] = corpus_path.stat().st_size
            manifest["output"]["sha256"] = hashlib.sha256(
                corpus_path.read_bytes()
            ).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            with self.assertRaisesRegex(
                ValueError,
                "every document must contain at least one token",
            ):
                experiment_module.preflight_experiment(
                    config_path,
                    project_root=root,
                )

    def test_rejects_sampling_prompt_and_invalid_budget_before_data_work(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config_path = self._build_project(root)
            original = json.loads(config_path.read_text(encoding="utf-8"))
            mutations = (
                (
                    "sampling",
                    lambda value: value["generation"].__setitem__(
                        "do_sample", True
                    ),
                    "do_sample must be false",
                ),
                (
                    "prompt",
                    lambda value: value["model"].__setitem__(
                        "prompt_version", "unknown"
                    ),
                    "prompt_version",
                ),
                (
                    "budget",
                    lambda value: value["agent"].__setitem__("max_steps", 2),
                    "leave one step",
                ),
            )
            for name, mutate, expected_message in mutations:
                with self.subTest(name=name):
                    config = json.loads(json.dumps(original))
                    mutate(config)
                    config_path.write_text(json.dumps(config), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, expected_message):
                        experiment_module.prepare_experiment(
                            config_path,
                            project_root=root,
                        )

    def test_runs_all_rollouts_before_gold_and_publishes_complete_output(
        self,
    ) -> None:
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

            output_dir = root / "outputs/react-test"
            predictions = tuple(
                iter_react_results_jsonl(output_dir / "predictions.jsonl")
            )
            metrics_text = (
                output_dir / "answer_retrieval_evidence_metrics.jsonl"
            ).read_text(encoding="utf-8")
            summary_text = (output_dir / "summary.json").read_text(
                encoding="utf-8"
            )

            self.assertEqual(len(factory_calls), 1)
            self.assertEqual(
                factory_calls[0],
                {
                    "model_id": "fake/model",
                    "model_revision": "fixed-revision",
                },
            )
            self.assertEqual(events, ["generate", "generate", "generate", "gold"])
            self.assertEqual([call[1] for call in generator.calls], [16, 16, 16])
            self.assertEqual(
                [result.sample_id for result in predictions],
                ["sample-001", "sample-002"],
            )
            self.assertTrue(predictions[0].is_valid_prediction)
            self.assertFalse(predictions[1].is_valid_prediction)
            self.assertEqual(predictions[1].failure_code, "invalid_json")
            self.assertEqual(summary["statistics"]["answer"]["mean_em"], 0.5)
            self.assertEqual(
                summary["statistics"]["retrieval"]["mean_document_recall"],
                0.5,
            )
            self.assertEqual(
                summary["statistics"]["evidence"]["mean_f1"],
                0.5,
            )
            self.assertEqual(
                summary["statistics"]["behavior"]["total_search_calls"],
                1,
            )
            self.assertEqual(summary["statistics"]["tokens"]["total"], 83)
            self.assertTrue(
                summary["provenance"]["gold_loaded_only_after_generation"]
            )
            self.assertNotIn("gold two", metrics_text)
            self.assertNotIn("gold two", summary_text)
            self.assertEqual(
                {path.name for path in output_dir.iterdir()},
                {
                    "predictions.jsonl",
                    "answer_retrieval_evidence_metrics.jsonl",
                    "summary.json",
                },
            )

    def test_summary_failure_does_not_publish_partial_experiment(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config_path = self._build_project(root)
            generator = SequenceFakeGenerator([])

            with patch.object(
                experiment_module,
                "_atomic_write_json",
                side_effect=RuntimeError("simulated summary failure"),
            ):
                with self.assertRaisesRegex(RuntimeError, "summary failure"):
                    experiment_module.run_experiment(
                        config_path,
                        project_root=root,
                        generator_factory=lambda **kwargs: generator,
                    )

            output_parent = root / "outputs"
            self.assertFalse((output_parent / "react-test").exists())
            self.assertEqual(list(output_parent.iterdir()), [])

    def test_existing_output_is_rejected_before_model_loading(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config_path = self._build_project(root)
            output_dir = root / "outputs/react-test"
            output_dir.mkdir(parents=True)
            factory_calls = []

            with self.assertRaisesRegex(FileExistsError, "already exists"):
                experiment_module.run_experiment(
                    config_path,
                    project_root=root,
                    generator_factory=lambda **kwargs: factory_calls.append(
                        kwargs
                    ),
                )
            self.assertEqual(factory_calls, [])


if __name__ == "__main__":
    unittest.main()
