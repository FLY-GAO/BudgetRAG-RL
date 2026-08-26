import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from budgetrag.agents.qwen import GenerationResult
from budgetrag.baselines.direct_jsonl import iter_direct_results_jsonl
from scripts.run_direct_debug_baseline import preflight_experiment, run_experiment


class SequenceFakeGenerator:
    """无GPU端到端测试使用的固定输出生成器。"""

    def __init__(self) -> None:
        self.outputs = iter(
            [
                GenerationResult("answer one", 20, 16),
                GenerationResult("wrong answer", 21, 4),
            ]
        )
        self.call_count = 0

    def generate(self, messages, *, max_new_tokens):
        self.call_count += 1
        return next(self.outputs)


class DirectDebugExperimentTest(unittest.TestCase):
    def _build_project(self, root: Path) -> Path:
        raw_root = root / "data/raw/fixed"
        raw_root.mkdir(parents=True)
        parquet_path = raw_root / "train.parquet"
        pq.write_table(
            pa.Table.from_pylist(
                [
                    {
                        "id": "sample-002",
                        "question": "Question two?",
                        "answer": "gold two",
                    },
                    {
                        "id": "sample-001",
                        "question": "Question one?",
                        "answer": "answer one",
                    },
                ]
            ),
            parquet_path,
        )
        parquet_sha256 = hashlib.sha256(parquet_path.read_bytes()).hexdigest()

        manifest_dir = root / "data/manifests"
        manifest_dir.mkdir(parents=True)
        raw_manifest_path = manifest_dir / "raw.json"
        raw_manifest = {
            "storage": {"raw_root": "data/raw/fixed"},
            "splits": {
                "train": {
                    "files": [
                        {
                            "path": "train.parquet",
                            "size_bytes": parquet_path.stat().st_size,
                            "sha256": parquet_sha256,
                        }
                    ]
                }
            },
        }
        raw_manifest_path.write_text(
            json.dumps(raw_manifest),
            encoding="utf-8",
        )
        raw_sha256 = hashlib.sha256(raw_manifest_path.read_bytes()).hexdigest()
        split_manifest_path = manifest_dir / "splits.json"
        split_manifest_path.write_text(
            json.dumps(
                {
                    "source_manifest_sha256": raw_sha256,
                    "splits": {
                        "debug": {"ids": ["sample-001", "sample-002"]}
                    },
                }
            ),
            encoding="utf-8",
        )

        config_dir = root / "configs/evaluation"
        config_dir.mkdir(parents=True)
        config_path = config_dir / "direct.json"
        config_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "run_name": "test_direct",
                    "status": "development_diagnostic",
                    "dataset": {
                        "raw_manifest": "data/manifests/raw.json",
                        "split_manifest": "data/manifests/splits.json",
                        "split": "debug",
                        "selection": "first_n",
                        "sample_count": 2,
                    },
                    "model": {
                        "model_id": "fake/model",
                        "model_revision": "fixed-revision",
                        "prompt_version": "direct_qa_v1",
                    },
                    "generation": {"max_new_tokens": 16, "do_sample": False},
                    "output_dir": "outputs/direct-test",
                }
            ),
            encoding="utf-8",
        )
        return config_path

    def test_runs_end_to_end_in_manifest_order_without_gold_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config_path = self._build_project(root)
            generator = SequenceFakeGenerator()
            factory_calls = []

            def factory(**kwargs):
                factory_calls.append(kwargs)
                return generator

            summary = run_experiment(
                config_path,
                project_root=root,
                generator_factory=factory,
            )

            output_dir = root / "outputs/direct-test"
            predictions = list(
                iter_direct_results_jsonl(output_dir / "predictions.jsonl")
            )
            metrics_lines = (output_dir / "answer_metrics.jsonl").read_text(
                encoding="utf-8"
            )
            metric_payloads = [
                json.loads(line) for line in metrics_lines.splitlines()
            ]
            summary_text = (output_dir / "summary.json").read_text(
                encoding="utf-8"
            )

            self.assertEqual(len(factory_calls), 1)
            self.assertEqual(generator.call_count, 2)
            self.assertEqual(
                [result.sample_id for result in predictions],
                ["sample-001", "sample-002"],
            )
            self.assertEqual(summary["sample_ids"], ["sample-001", "sample-002"])
            self.assertEqual(summary["statistics"]["answer"]["mean_em"], 0.5)
            self.assertEqual(summary["statistics"]["tokens"]["total"], 61)
            self.assertEqual(
                summary["statistics"]["tokens"][
                    "reached_generation_limit_count"
                ],
                1,
            )
            self.assertEqual(
                [
                    item["diagnostics"]["reached_generation_limit"]
                    for item in metric_payloads
                ],
                [True, False],
            )
            # Gold文本不复制到模型预测、逐样本指标或汇总中，避免混淆数据边界。
            self.assertNotIn("gold two", metrics_lines)
            self.assertNotIn("gold two", summary_text)
            self.assertNotIn("gold two", (output_dir / "predictions.jsonl").read_text())

    def test_preflight_validates_inputs_without_model_or_output_writes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config_path = self._build_project(root)

            payload = preflight_experiment(config_path, project_root=root)

            self.assertEqual(payload["sample_count"], 2)
            self.assertEqual(payload["debug_split_size"], 2)
            self.assertEqual(payload["first_sample_id"], "sample-001")
            self.assertEqual(payload["last_sample_id"], "sample-002")
            self.assertEqual(payload["train_file_count"], 1)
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
                run_experiment(
                    config_path,
                    project_root=root,
                    generator_factory=lambda **kwargs: factory_calls.append(kwargs),
                )
            self.assertEqual(factory_calls, [])


if __name__ == "__main__":
    unittest.main()
