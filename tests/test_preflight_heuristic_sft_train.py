import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from budgetrag.datasets.splits import create_split_ids
from scripts import preflight_heuristic_sft_train as preflight_module


class FakeChatTemplateTokenizer:
    eos_token_id = 99

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        return_dict: bool,
    ) -> object:
        if add_generation_prompt:
            return [10, 11, 12]
        return [10, 11, 12, 20, self.eos_token_id, 30]


class HeuristicSFTTrainPreflightTest(unittest.TestCase):
    def _write_parquet(self, path: Path, records: list[dict[str, object]]) -> dict[str, object]:
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(records), path)
        return {
            "path": path.name,
            "size_bytes": path.stat().st_size,
            "num_rows": len(records),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    @staticmethod
    def _id_hash(sample_ids: list[str]) -> str:
        text = "".join(f"{sample_id}\n" for sample_id in sorted(sample_ids))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @staticmethod
    def _sample(sample_id: str) -> dict[str, object]:
        title = f"Document {sample_id}"
        return {
            "id": sample_id,
            "question": f"What answer is in {title}?",
            "answer": "answer",
            "supporting_facts": {"title": [title], "sent_id": [0]},
            "context": {
                "title": [title],
                "sentences": [["The answer is answer."]],
            },
        }

    def _build_project(self, root: Path) -> tuple[list[str], Path, Path]:
        namespace = "test/sft-preflight-v1"
        official_train_ids = ["train-4", "train-1", "train-3", "train-0"]
        official_validation_ids = ["official-validation-0"]
        split_ids = create_split_ids(
            official_train_ids,
            official_validation_ids,
            namespace=namespace,
            debug_size=1,
            validation_size=1,
        )
        raw_root = root / "data/raw/fixed"
        train_path = raw_root / "train.parquet"
        validation_path = raw_root / "validation.parquet"
        train_info = self._write_parquet(
            train_path,
            [self._sample(sample_id) for sample_id in official_train_ids],
        )
        validation_info = self._write_parquet(
            validation_path,
            [self._sample(official_validation_ids[0])],
        )
        manifest_dir = root / "data/manifests"
        manifest_dir.mkdir(parents=True)
        raw_manifest_path = manifest_dir / "hotpotqa_distractor_1908d6af.json"
        raw_manifest = {
            "dataset": {"revision": "fixed-data-revision"},
            "storage": {"raw_root": "data/raw/fixed"},
            "splits": {
                "train": {"files": [train_info]},
                "validation": {"files": [validation_info]},
            },
        }
        raw_manifest_path.write_text(json.dumps(raw_manifest), encoding="utf-8")
        raw_hash = hashlib.sha256(raw_manifest_path.read_bytes()).hexdigest()
        split_manifest_path = manifest_dir / "hotpotqa_distractor_splits_v1.json"
        split_records = {
            name: {
                "num_rows": len(ids),
                "ids_sha256": self._id_hash(ids),
                **({"ids": sorted(ids)} if name in {"debug", "validation"} else {}),
            }
            for name, ids in split_ids.items()
        }
        split_manifest = {
            "source_manifest": "data/manifests/hotpotqa_distractor_1908d6af.json",
            "source_manifest_sha256": raw_hash,
            "algorithm": {
                "namespace": namespace,
                "debug_size": 1,
                "validation_size": 1,
            },
            "splits": split_records,
        }
        split_manifest_path.write_text(json.dumps(split_manifest), encoding="utf-8")
        return split_ids["train"], raw_manifest_path, split_manifest_path

    def test_runs_fixed_train_prefix_without_writing_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            train_ids, _, _ = self._build_project(root)
            factory_calls: list[tuple[object, dict[str, object]]] = []

            def tokenizer_factory(model_id: str, **kwargs: object) -> FakeChatTemplateTokenizer:
                factory_calls.append((model_id, kwargs))
                return FakeChatTemplateTokenizer()

            payload = preflight_module.run_preflight(
                project_root=root,
                sample_count=2,
                top_k=1,
                tokenizer_factory=tokenizer_factory,
            )

            self.assertEqual(payload["project_train_size"], 2)
            self.assertEqual(payload["first_sample_id"], train_ids[0])
            self.assertEqual(payload["last_sample_id"], train_ids[1])
            self.assertEqual(payload["max_length"], 4096)
            self.assertEqual(payload["statistics"]["accepted_count"], 2)  # type: ignore[index]
            self.assertEqual(payload["statistics"]["build_rejected_count"], 0)  # type: ignore[index]
            self.assertFalse(payload["output_written"])
            self.assertEqual(
                factory_calls,
                [
                    (
                        preflight_module.DEFAULT_MODEL_ID,
                        {
                            "revision": preflight_module.DEFAULT_MODEL_REVISION,
                            "local_files_only": True,
                        },
                    )
                ],
            )
            self.assertFalse((root / "outputs").exists())

    def test_runs_fixed_internal_validation_prefix_with_validation_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            _, _, split_manifest_path = self._build_project(root)
            split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
            validation_id = split_manifest["splits"]["validation"]["ids"][0]

            prepared = preflight_module.prepare_preflight_inputs(
                project_root=root,
                sample_count=1,
                split=preflight_module.SFTSplit.VALIDATION,
            )
            payload = preflight_module.run_preflight(
                project_root=root,
                sample_count=1,
                top_k=1,
                split="validation",
                tokenizer_factory=lambda *args, **kwargs: FakeChatTemplateTokenizer(),
            )

            self.assertEqual(prepared.split, preflight_module.SFTSplit.VALIDATION)
            self.assertEqual(prepared.project_split_size, 1)
            self.assertEqual(prepared.inputs[0].source.sample_id, validation_id)
            self.assertEqual(
                prepared.inputs[0].source.split,
                preflight_module.SFTSplit.VALIDATION,
            )
            self.assertEqual(payload["project_split"], "validation")
            self.assertEqual(payload["project_split_size"], 1)
            self.assertNotIn("project_train_size", payload)

    def test_rejects_split_manifest_drift_before_loading_tokenizer(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            _, _, split_manifest_path = self._build_project(root)
            split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
            split_manifest["splits"]["train"]["ids_sha256"] = "0" * 64
            split_manifest_path.write_text(json.dumps(split_manifest), encoding="utf-8")
            calls: list[object] = []

            with self.assertRaisesRegex(ValueError, "train IDs do not match"):
                preflight_module.run_preflight(
                    project_root=root,
                    sample_count=1,
                    tokenizer_factory=lambda *args, **kwargs: calls.append(args),
                )

            self.assertEqual(calls, [])

    def test_rejects_tampered_parquet_and_excessive_sample_count(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            self._build_project(root)
            with self.assertRaisesRegex(ValueError, "exceeds"):
                preflight_module.prepare_preflight_inputs(
                    project_root=root,
                    sample_count=3,
                )

            train_path = root / "data/raw/fixed/train.parquet"
            with train_path.open("ab") as stream:
                stream.write(b"tampered")
            with self.assertRaisesRegex(ValueError, "size mismatch"):
                preflight_module.prepare_preflight_inputs(
                    project_root=root,
                    sample_count=1,
                )

    def test_rejects_runtime_parameters_before_data_or_tokenizer_work(self) -> None:
        calls: list[object] = []
        with self.assertRaisesRegex(ValueError, "top_k"):
            preflight_module.run_preflight(
                project_root=Path("missing-project"),
                sample_count=1,
                top_k=0,
                tokenizer_factory=lambda *args, **kwargs: calls.append(args),
            )
        self.assertEqual(calls, [])

    def test_builds_and_strictly_reloads_canonical_train_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            train_ids, _, _ = self._build_project(root)
            output_directory = root / "data/processed/sft"
            output_directory.mkdir(parents=True)

            payload = preflight_module.build_train_dataset(
                project_root=root,
                output_path=Path("data/processed/sft/train.jsonl"),
                sample_count=2,
                top_k=1,
                tokenizer_factory=lambda *args, **kwargs: FakeChatTemplateTokenizer(),
            )
            output_path = root / str(payload["output_path"])
            restored = tuple(
                preflight_module.iter_sft_trajectories_jsonl(
                    output_path,
                    expected_split=preflight_module.SFTSplit.TRAIN,
                )
            )

            self.assertTrue(payload["output_written"])
            self.assertEqual(payload["trajectory_count"], 2)
            self.assertEqual(payload["statistics"]["accepted_count"], 2)  # type: ignore[index]
            self.assertEqual(
                [item.source.sample_id for item in restored],
                train_ids,
            )
            self.assertEqual(
                payload["output_sha256"],
                hashlib.sha256(output_path.read_bytes()).hexdigest(),
            )
            self.assertEqual(list(output_directory.iterdir()), [output_path])

    def test_builds_validation_jsonl_and_manifest_with_strict_split(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            self._build_project(root)
            output_directory = root / "data/processed/sft"
            output_directory.mkdir(parents=True)
            output_relative = Path("data/processed/sft/validation.jsonl")

            dataset_payload = preflight_module.build_split_dataset(
                project_root=root,
                output_path=output_relative,
                sample_count=1,
                top_k=1,
                split=preflight_module.SFTSplit.VALIDATION,
                tokenizer_factory=lambda *args, **kwargs: FakeChatTemplateTokenizer(),
            )
            restored = tuple(
                preflight_module.iter_sft_trajectories_jsonl(
                    root / output_relative,
                    expected_split=preflight_module.SFTSplit.VALIDATION,
                )
            )
            manifest_payload = preflight_module.build_split_dataset_manifest(
                project_root=root,
                dataset_path=output_relative,
                manifest_path=Path("data/manifests/sft_validation.json"),
                generation_git_commit="b" * 40,
                sample_count=1,
                top_k=1,
                split="validation",
                tokenizer_factory=lambda *args, **kwargs: FakeChatTemplateTokenizer(),
            )

            self.assertEqual(dataset_payload["project_split"], "validation")
            self.assertEqual(len(restored), 1)
            self.assertEqual(
                restored[0].source.split,
                preflight_module.SFTSplit.VALIDATION,
            )
            self.assertEqual(
                manifest_payload["sources"]["project_split"],  # type: ignore[index]
                "validation",
            )
            self.assertEqual(
                manifest_payload["selection"]["method"],  # type: ignore[index]
                "project_validation_prefix",
            )
            self.assertEqual(
                manifest_payload["selection"]["project_validation_size"],  # type: ignore[index]
                1,
            )

    def test_existing_output_fails_before_data_or_tokenizer_work(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output_path = root / "data/processed/sft/train.jsonl"
            output_path.parent.mkdir(parents=True)
            output_path.write_text("old complete content\n", encoding="utf-8")
            calls: list[object] = []

            with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
                preflight_module.build_train_dataset(
                    project_root=root,
                    output_path=Path("data/processed/sft/train.jsonl"),
                    tokenizer_factory=lambda *args, **kwargs: calls.append(args),
                )

            self.assertEqual(calls, [])
            self.assertEqual(
                output_path.read_text(encoding="utf-8"),
                "old complete content\n",
            )

    def test_output_must_stay_inside_processed_data_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            calls: list[object] = []

            with self.assertRaisesRegex(ValueError, "inside data/processed"):
                preflight_module.build_train_dataset(
                    project_root=root,
                    output_path=Path("outputs/train.jsonl"),
                    tokenizer_factory=lambda *args, **kwargs: calls.append(args),
                )

            self.assertEqual(calls, [])
            self.assertFalse((root / "outputs/train.jsonl").exists())

    def test_failed_staging_verification_publishes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            self._build_project(root)
            output_directory = root / "data/processed/sft"
            output_directory.mkdir(parents=True)
            output_path = output_directory / "train.jsonl"

            with patch.object(
                preflight_module,
                "iter_sft_trajectories_jsonl",
                return_value=iter(()),
            ):
                with self.assertRaisesRegex(RuntimeError, "does not match"):
                    preflight_module.build_train_dataset(
                        project_root=root,
                        output_path=Path("data/processed/sft/train.jsonl"),
                        sample_count=2,
                        top_k=1,
                        tokenizer_factory=lambda *args, **kwargs: FakeChatTemplateTokenizer(),
                    )

            self.assertFalse(output_path.exists())
            self.assertEqual(list(output_directory.iterdir()), [])

    def test_builds_manifest_only_after_rebuilding_identical_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (
                train_ids,
                raw_manifest_path,
                split_manifest_path,
            ) = self._build_project(root)
            output_path = root / "data/processed/sft/train.jsonl"
            output_path.parent.mkdir(parents=True)
            preflight_module.build_train_dataset(
                project_root=root,
                output_path=Path("data/processed/sft/train.jsonl"),
                sample_count=2,
                top_k=1,
                tokenizer_factory=lambda *args, **kwargs: FakeChatTemplateTokenizer(),
            )

            payload = preflight_module.build_train_dataset_manifest(
                project_root=root,
                dataset_path=Path("data/processed/sft/train.jsonl"),
                manifest_path=Path("data/manifests/sft_train.json"),
                generation_git_commit="a" * 40,
                sample_count=2,
                top_k=1,
                tokenizer_factory=lambda *args, **kwargs: FakeChatTemplateTokenizer(),
            )
            manifest_path = root / str(payload["manifest_path"])
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

            self.assertTrue(payload["manifest_written"])
            self.assertEqual(manifest["selection"]["candidate_count"], 2)
            self.assertEqual(
                manifest["selection"]["first_candidate_sample_id"],
                train_ids[0],
            )
            self.assertEqual(manifest["output"]["trajectory_count"], 2)
            self.assertEqual(manifest["output"]["decision_example_count"], 4)
            self.assertEqual(
                manifest["output"]["sha256"],
                hashlib.sha256(output_path.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                manifest["sources"]["raw_manifest_sha256"],
                hashlib.sha256(raw_manifest_path.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                manifest["sources"]["split_manifest_sha256"],
                hashlib.sha256(split_manifest_path.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                payload["manifest_sha256"],
                hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            )

    def test_manifest_rejects_dataset_from_different_candidate_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            self._build_project(root)
            output_path = root / "data/processed/sft/train.jsonl"
            output_path.parent.mkdir(parents=True)
            preflight_module.build_train_dataset(
                project_root=root,
                output_path=Path("data/processed/sft/train.jsonl"),
                sample_count=2,
                top_k=1,
                tokenizer_factory=lambda *args, **kwargs: FakeChatTemplateTokenizer(),
            )

            with self.assertRaisesRegex(ValueError, "does not match trajectories"):
                preflight_module.build_train_dataset_manifest(
                    project_root=root,
                    dataset_path=Path("data/processed/sft/train.jsonl"),
                    manifest_path=Path("data/manifests/sft_train.json"),
                    generation_git_commit="a" * 40,
                    sample_count=1,
                    top_k=1,
                    tokenizer_factory=lambda *args, **kwargs: FakeChatTemplateTokenizer(),
                )

            self.assertFalse((root / "data/manifests/sft_train.json").exists())

    def test_existing_manifest_fails_before_data_or_tokenizer_work(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            dataset_path = root / "data/processed/sft/train.jsonl"
            dataset_path.parent.mkdir(parents=True)
            dataset_path.write_text("not read\n", encoding="utf-8")
            manifest_path = root / "data/manifests/sft_train.json"
            manifest_path.parent.mkdir(parents=True)
            manifest_path.write_text("old manifest\n", encoding="utf-8")
            calls: list[object] = []

            with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
                preflight_module.build_train_dataset_manifest(
                    project_root=root,
                    dataset_path=Path("data/processed/sft/train.jsonl"),
                    manifest_path=Path("data/manifests/sft_train.json"),
                    generation_git_commit="a" * 40,
                    tokenizer_factory=lambda *args, **kwargs: calls.append(args),
                )

            self.assertEqual(calls, [])
            self.assertEqual(
                manifest_path.read_text(encoding="utf-8"),
                "old manifest\n",
            )

    def test_manifest_paths_and_generation_commit_are_strict(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            dataset_path = root / "data/processed/sft/train.jsonl"
            dataset_path.parent.mkdir(parents=True)
            dataset_path.write_text("not read\n", encoding="utf-8")
            (root / "data/manifests").mkdir(parents=True)
            calls: list[object] = []

            with self.assertRaisesRegex(ValueError, "full 40-character"):
                preflight_module.build_train_dataset_manifest(
                    project_root=root,
                    dataset_path=Path("data/processed/sft/train.jsonl"),
                    manifest_path=Path("data/manifests/sft_train.json"),
                    generation_git_commit="abc123",
                    tokenizer_factory=lambda *args, **kwargs: calls.append(args),
                )
            with self.assertRaisesRegex(ValueError, "inside data/manifests"):
                preflight_module.build_train_dataset_manifest(
                    project_root=root,
                    dataset_path=Path("data/processed/sft/train.jsonl"),
                    manifest_path=Path("reports/sft_train.json"),
                    generation_git_commit="a" * 40,
                    tokenizer_factory=lambda *args, **kwargs: calls.append(args),
                )

            self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
