"""验证M5评价的信息边界、动作分母和已存在输出保护，不加载GPU模型。"""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from budgetrag.agents.qwen import GenerationResult
from budgetrag.baselines.react import ReActConfig, run_react
from budgetrag.baselines.react_batch import ReActGenerationInput, ReActGold
from budgetrag.retrieval.corpus import build_document_record
from scripts import evaluate_sft_agent as module


class FakeGenerator:
    """按预定动作输出，用事件顺序确认Gold不会在生成前加载。"""

    def __init__(self, outputs, events):
        self.outputs = iter(outputs)
        self.events = events

    def generate(self, messages, *, max_new_tokens):
        self.events.append("generate")
        return GenerationResult(next(self.outputs), 100, 20)


class SFTAgentEvaluationTest(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(module.DEFAULT_CONFIG.read_text(encoding="utf-8"))
        self.document = build_document_record("Paris", ["Paris is in France."])
        self.item = ReActGenerationInput("sample", "Where is Paris?", (self.document,))

    def test_config_rejects_test_and_invalid_overrides(self):
        for key, value in (("split", "test"), ("sample_count", True), ("prompt_version", "new")):
            config = copy.deepcopy(self.config)
            config[key] = value
            with self.assertRaises(ValueError):
                module.validate_config(config)

    def test_behavior_separates_schema_environment_and_episode_denominators(self):
        generator = FakeGenerator([
            '{"action":"search","query":"Paris"}',
            '{"action":"answer","answer":"France","evidence":["missing:sent:0"]}',
        ], [])
        result = run_react(self.item.sample_id, self.item.question, self.item.documents,
                           generator, config=ReActConfig(top_k=1))
        stats = module.behavior_statistics((result,))
        self.assertEqual(stats["schema_valid_action_rate"], 1)
        self.assertEqual(stats["environment_valid_action_rate"], 0.5)
        self.assertEqual(stats["episode_completion_rate"], 0)
        self.assertEqual(stats["termination_counts"], {"unknown_evidence": 1})

    def test_run_connects_gold_only_after_generation_and_protects_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "pyproject.toml").write_text("# fixture", encoding="utf-8")
            for relative in (module.data.RAW_MANIFEST_PATH, module.data.SPLIT_MANIFEST_PATH):
                (root / relative).parent.mkdir(parents=True, exist_ok=True)
                (root / relative).write_text("{}", encoding="utf-8")
            config_path = root / "config.json"
            config_path.write_text(json.dumps(self.config), encoding="utf-8")
            events = []
            generator = FakeGenerator(['{"action":"answer","answer":"France","evidence":[]}'], events)

            def gold_loader(*args):
                self.assertEqual(events, ["generate"])
                events.append("gold")
                return {"sample": ReActGold("France", (("Paris", 0),))}

            with (
                patch.object(module, "prepare_inputs", return_value=((self.item,), ())) as prepare,
                patch.object(module.react, "_load_gold_after_generation", side_effect=gold_loader),
            ):
                summary = module.run_evaluation(config_path, root=root, policy="react", sample_count=1,
                                                 generator_factory=lambda **kwargs: generator)
                self.assertEqual(summary["statistics"]["answer"]["mean_em"], 1)
                self.assertEqual(summary["action_acceptance"]["episode_completion_rate"], 1)
                self.assertIsNone(summary["adapter"])
                prepare.reset_mock()
                with self.assertRaises(FileExistsError):
                    module.run_evaluation(config_path, root=root, policy="react", sample_count=1)
                prepare.assert_not_called()

    def test_validation_selection_reads_no_gold_or_test_file(self):
        """使用临时真实Parquet，删除Test文件仍能选取固定Validation前缀。"""
        import pyarrow as pa
        import pyarrow.parquet as pq
        from budgetrag.datasets.splits import create_split_ids

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw_dir = root / "data/raw"
            raw_dir.mkdir(parents=True)
            train = raw_dir / "train.parquet"
            records = [{"id": str(i), "question": "Where is Paris?",
                        "context": {"title": ["Paris"], "sentences": [["Paris is in France."]]}}
                       for i in range(6)]
            pq.write_table(pa.Table.from_pylist(records), train)
            algorithm = {"namespace": "test", "debug_size": 1, "validation_size": 3}
            split_ids = create_split_ids([row["id"] for row in records], [], **algorithm)
            manifest_dir = root / "data/manifests"
            manifest_dir.mkdir(parents=True)
            raw_path = root / module.data.RAW_MANIFEST_PATH
            raw_path.write_text(json.dumps({"storage": {"raw_root": "data/raw"}, "splits": {
                "train": {"files": [{"path": "train.parquet", "size_bytes": train.stat().st_size,
                                      "sha256": module.data._file_sha256(train)}]}}}), encoding="utf-8")
            split_path = root / module.data.SPLIT_MANIFEST_PATH
            split_path.write_text(json.dumps({"algorithm": algorithm,
                "source_manifest": module.data.RAW_MANIFEST_PATH.as_posix(),
                "source_manifest_sha256": module.data._file_sha256(raw_path),
                "splits": {name: {"num_rows": len(ids), "ids_sha256": module.data._hash_id_list(ids)}
                           for name, ids in split_ids.items()}}), encoding="utf-8")
            inputs, _ = module.prepare_inputs(root, 2)
            self.assertEqual([item.sample_id for item in inputs], split_ids["validation"][:2])
            self.assertFalse(hasattr(inputs[0], "gold_answer"))
            with self.assertRaises(ValueError):
                module.prepare_inputs(root, 4)

    def test_shards_merge_in_original_order_and_reject_missing_or_corrupt_files(self):
        """不等长分片仍必须完整覆盖；损坏文件不能混进阶段汇总。"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "pyproject.toml").write_text("# fixture", encoding="utf-8")
            for relative in (module.data.RAW_MANIFEST_PATH, module.data.SPLIT_MANIFEST_PATH):
                (root / relative).parent.mkdir(parents=True, exist_ok=True)
                (root / relative).write_text("{}", encoding="utf-8")
            config_path = root / "config.json"
            config_path.write_text(json.dumps(self.config), encoding="utf-8")
            items = tuple(ReActGenerationInput(str(i), self.item.question, self.item.documents) for i in range(3))
            gold = {item.sample_id: ReActGold("France", (("Paris", 0),)) for item in items}
            with (
                patch.object(module, "prepare_inputs", return_value=(items, ())),
                patch.object(module.react, "_load_gold_after_generation", side_effect=lambda ids, paths: {i: gold[i] for i in ids}),
            ):
                for index, outputs in enumerate([
                    ['{"action":"answer","answer":"France","evidence":[]}', 'bad json'],
                    ['{"action":"answer","answer":"France","evidence":[]}'],
                ]):
                    module.run_evaluation(config_path, root=root, policy="react", sample_count=3,
                                          shard_count=2, shard_index=index,
                                          generator_factory=lambda **kwargs: FakeGenerator(outputs, []))
                    if index == 0:
                        with self.assertRaises(FileNotFoundError):
                            module.merge_shards(config_path, root=root, policy="react", shard_count=2, sample_count=3)
                prediction = root / self.config["output_root"] / "react_first3_shard1of2/predictions.jsonl"
                original = prediction.read_bytes()
                prediction.write_bytes(original + b"\n")
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    module.merge_shards(config_path, root=root, policy="react", shard_count=2, sample_count=3)
                prediction.write_bytes(original)
                summary = module.merge_shards(config_path, root=root, policy="react", shard_count=2, sample_count=3)
                self.assertEqual(summary["sample_ids"], ["0", "1", "2"])
                self.assertAlmostEqual(summary["action_acceptance"]["environment_valid_action_rate"], 2/3)


if __name__ == "__main__":
    unittest.main()
