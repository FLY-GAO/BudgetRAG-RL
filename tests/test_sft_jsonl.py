import json
import tempfile
import unittest
from pathlib import Path

from budgetrag.environment.actions import AnswerAction, serialize_action
from budgetrag.environment.episode import EpisodeState
from budgetrag.environment.loop import step_from_text
from budgetrag.retrieval.bm25 import BM25Index
from budgetrag.retrieval.corpus import build_document_record
from budgetrag.training.sft_jsonl import (
    SFTTrajectoryJsonlError,
    iter_sft_trajectories_jsonl,
    write_sft_trajectories_jsonl,
)
from budgetrag.training.sft_schema import (
    CanonicalSFTTrajectory,
    SFTSource,
    SFTSplit,
)
from budgetrag.trajectories.schema import Trajectory


class SFTTrajectoryJsonlTest(unittest.TestCase):
    def setUp(self) -> None:
        document = build_document_record(
            "Arithmetic",
            ["Two plus three equals five."],
        )
        self.index = BM25Index([document])

    def build_trajectory(
        self,
        sample_id: str,
        *,
        split: SFTSplit = SFTSplit.TRAIN,
        builder: str = "heuristic_gold_v1",
    ) -> CanonicalSFTTrajectory:
        """创建零搜索正向轨迹，让测试只聚焦文件协议。"""
        initial_state = EpisodeState.start("What is two plus three?", 1)
        answer_text = serialize_action(AnswerAction("5", ()))
        answer_step = step_from_text(
            initial_state,
            answer_text,
            self.index,
            top_k=1,
        )
        trajectory = Trajectory(
            sample_id=sample_id,
            top_k=1,
            initial_state=initial_state,
        ).append(answer_step)
        source = SFTSource(
            sample_id=sample_id,
            split=split,
            builder=builder,
            data_revision="hotpotqa-revision",
            prompt_version="react_agent_v1",
        )
        return CanonicalSFTTrajectory(source, trajectory)

    def test_atomically_writes_and_streams_one_split(self) -> None:
        trajectories = (
            self.build_trajectory("train-001"),
            self.build_trajectory("train-002"),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"

            count = write_sft_trajectories_jsonl(path, trajectories)
            loaded = tuple(
                iter_sft_trajectories_jsonl(
                    path,
                    expected_split=SFTSplit.TRAIN,
                )
            )
            lines = path.read_text(encoding="utf-8").splitlines()

        self.assertEqual(count, 2)
        self.assertEqual(loaded, trajectories)
        self.assertEqual(lines, [item.to_json() for item in trajectories])

    def test_failed_iteration_and_empty_input_preserve_old_file(self) -> None:
        trajectory = self.build_trajectory("train-001")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            path.write_text("old complete content\n", encoding="utf-8")

            def broken_input():
                yield trajectory
                raise RuntimeError("simulated construction failure")

            with self.assertRaisesRegex(RuntimeError, "construction failure"):
                write_sft_trajectories_jsonl(path, broken_input())
            self.assertEqual(
                path.read_text(encoding="utf-8"),
                "old complete content\n",
            )
            self.assertEqual(list(Path(directory).iterdir()), [path])

            with self.assertRaisesRegex(ValueError, "at least one"):
                write_sft_trajectories_jsonl(path, ())
            self.assertEqual(
                path.read_text(encoding="utf-8"),
                "old complete content\n",
            )
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_writer_rejects_duplicate_ids_and_mixed_splits(self) -> None:
        first = self.build_trajectory("train-001")
        duplicate_sample = self.build_trajectory(
            "train-001",
            builder="heuristic_gold_v2",
        )
        validation = self.build_trajectory(
            "validation-001",
            split=SFTSplit.VALIDATION,
        )

        cases = (
            ((first, first), "duplicate trajectory_id"),
            ((first, duplicate_sample), "duplicate sample_id"),
            ((first, validation), "mixed SFT splits"),
        )
        for trajectories, expected_message in cases:
            with self.subTest(expected_message=expected_message):
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "train.jsonl"
                    path.write_text("old complete content\n", encoding="utf-8")

                    with self.assertRaisesRegex(ValueError, expected_message):
                        write_sft_trajectories_jsonl(path, trajectories)

                    self.assertEqual(
                        path.read_text(encoding="utf-8"),
                        "old complete content\n",
                    )
                    self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_reader_reports_blank_malformed_and_duplicate_json_fields(self) -> None:
        valid_line = self.build_trajectory("train-001").to_json()
        bad_lines = (
            ("", "blank line"),
            ('{"schema_version":', "invalid JSON"),
            ('{"x":1,"x":2}', "duplicate JSON field"),
            ('{"x":NaN}', "non-standard JSON constant"),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            for bad_line, expected_message in bad_lines:
                with self.subTest(expected_message=expected_message):
                    path.write_text(
                        valid_line + "\n" + bad_line + "\n",
                        encoding="utf-8",
                    )
                    with self.assertRaises(SFTTrajectoryJsonlError) as context:
                        tuple(iter_sft_trajectories_jsonl(path))
                    self.assertEqual(context.exception.line_number, 2)
                    self.assertIn(expected_message, str(context.exception))

    def test_reader_revalidates_payload_and_reports_exact_line(self) -> None:
        first = self.build_trajectory("train-001")
        tampered = json.loads(
            self.build_trajectory("train-002").to_json()
        )
        tampered["source"]["builder"] = "tampered"

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            path.write_text(
                first.to_json()
                + "\n"
                + json.dumps(tampered, ensure_ascii=False)
                + "\n",
                encoding="utf-8",
            )

            with self.assertRaises(SFTTrajectoryJsonlError) as context:
                tuple(iter_sft_trajectories_jsonl(path))

        self.assertEqual(context.exception.line_number, 2)
        self.assertIn("trajectory_id does not match", str(context.exception))

    def test_reader_rejects_duplicates_mixed_and_unexpected_split(self) -> None:
        first = self.build_trajectory("train-001")
        duplicate_sample = self.build_trajectory(
            "train-001",
            builder="heuristic_gold_v2",
        )
        validation = self.build_trajectory(
            "validation-001",
            split=SFTSplit.VALIDATION,
        )
        cases = (
            (
                first.to_json() + "\n" + first.to_json() + "\n",
                None,
                2,
                "duplicate trajectory_id",
            ),
            (
                first.to_json() + "\n" + duplicate_sample.to_json() + "\n",
                None,
                2,
                "duplicate sample_id",
            ),
            (
                first.to_json() + "\n" + validation.to_json() + "\n",
                None,
                2,
                "mixed SFT splits",
            ),
            (
                validation.to_json() + "\n",
                SFTSplit.TRAIN,
                1,
                "expected train, got validation",
            ),
        )

        for content, expected_split, line_number, expected_message in cases:
            with self.subTest(expected_message=expected_message):
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "data.jsonl"
                    path.write_text(content, encoding="utf-8")

                    with self.assertRaises(SFTTrajectoryJsonlError) as context:
                        tuple(
                            iter_sft_trajectories_jsonl(
                                path,
                                expected_split=expected_split,
                            )
                        )
                    self.assertEqual(context.exception.line_number, line_number)
                    self.assertIn(expected_message, str(context.exception))


if __name__ == "__main__":
    unittest.main()
