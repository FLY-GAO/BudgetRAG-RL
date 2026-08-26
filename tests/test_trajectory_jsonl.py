import json
import tempfile
import unittest
from pathlib import Path

from budgetrag.environment.episode import EpisodeState
from budgetrag.environment.loop import step_from_text
from budgetrag.retrieval.bm25 import BM25Index
from budgetrag.retrieval.corpus import build_document_record
from budgetrag.trajectories.jsonl import (
    TrajectoryJsonlError,
    iter_trajectories_jsonl,
    write_trajectories_jsonl,
)
from budgetrag.trajectories.schema import Trajectory


class TrajectoryJsonlTest(unittest.TestCase):
    def setUp(self) -> None:
        document = build_document_record(
            "Ed Wood",
            ["Ed Wood was an American filmmaker."],
        )
        self.index = BM25Index([document])

    def build_answered_trajectory(self, sample_id: str) -> Trajectory:
        """创建不需搜索的成功轨迹，专注测试文件层而非Retriever。"""
        initial_state = EpisodeState.start("Who was Ed Wood?", 0)
        step = step_from_text(
            initial_state,
            '{"action":"answer","answer":"An American filmmaker","evidence":[]}',
            self.index,
            top_k=1,
        )
        return Trajectory(sample_id, 1, initial_state).append(step)

    def build_invalid_trajectory(self, sample_id: str) -> Trajectory:
        """创建Parser失败轨迹，验证错误终态也能完整保存和恢复。"""
        initial_state = EpisodeState.start("Who was Ed Wood?", 1)
        step = step_from_text(
            initial_state,
            "not valid JSON",
            self.index,
            top_k=1,
        )
        return Trajectory(sample_id, 1, initial_state).append(step)

    def test_atomically_writes_and_streams_multiple_trajectory_types(self) -> None:
        trajectories = (
            self.build_answered_trajectory("success-001"),
            self.build_invalid_trajectory("invalid-001"),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectories.jsonl"

            count = write_trajectories_jsonl(path, trajectories)
            loaded = tuple(iter_trajectories_jsonl(path))
            lines = path.read_text(encoding="utf-8").splitlines()

        self.assertEqual(count, 2)
        self.assertEqual(loaded, trajectories)
        self.assertEqual(
            lines,
            [trajectory.to_json() for trajectory in trajectories],
        )

    def test_failed_write_preserves_old_file_and_cleans_temporary_file(self) -> None:
        trajectory = self.build_answered_trajectory("success-001")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectories.jsonl"
            path.write_text("old complete content\n", encoding="utf-8")

            def broken_input():
                yield trajectory
                raise RuntimeError("simulated rollout failure")

            with self.assertRaisesRegex(RuntimeError, "simulated rollout failure"):
                write_trajectories_jsonl(path, broken_input())

            self.assertEqual(
                path.read_text(encoding="utf-8"),
                "old complete content\n",
            )
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_reports_exact_line_for_blank_or_malformed_json(self) -> None:
        valid_line = self.build_answered_trajectory("success-001").to_json()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectories.jsonl"
            for bad_line, expected_message in (
                ("", "blank line"),
                ('{"schema_version":', "invalid JSON"),
                ('{"x":1,"x":2}', "duplicate JSON field"),
            ):
                with self.subTest(bad_line=bad_line):
                    path.write_text(
                        valid_line + "\n" + bad_line + "\n",
                        encoding="utf-8",
                    )
                    with self.assertRaises(TrajectoryJsonlError) as context:
                        tuple(iter_trajectories_jsonl(path))
                    self.assertEqual(context.exception.line_number, 2)
                    self.assertIn(expected_message, str(context.exception))

    def test_reports_payload_error_with_line_number(self) -> None:
        payload = self.build_answered_trajectory("success-001").to_payload()
        payload["schema_version"] = 99
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectories.jsonl"
            path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

            with self.assertRaises(TrajectoryJsonlError) as context:
                tuple(iter_trajectories_jsonl(path))

        self.assertEqual(context.exception.line_number, 1)
        self.assertIn(
            "unsupported trajectory schema version",
            str(context.exception),
        )

    def test_rejects_non_trajectory_without_replacing_existing_target(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectories.jsonl"
            path.write_text("old complete content\n", encoding="utf-8")

            with self.assertRaisesRegex(TypeError, r"trajectories\[0\]"):
                write_trajectories_jsonl(
                    path,
                    ["not a trajectory"],  # type: ignore[list-item]
                )

            self.assertEqual(
                path.read_text(encoding="utf-8"),
                "old complete content\n",
            )


if __name__ == "__main__":
    unittest.main()
