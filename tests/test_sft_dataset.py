import tempfile
import unittest
from pathlib import Path

from budgetrag.environment.actions import (
    AnswerAction,
    SearchAction,
    serialize_action,
)
from budgetrag.environment.episode import EpisodeState
from budgetrag.environment.loop import step_from_text
from budgetrag.retrieval.bm25 import BM25Index
from budgetrag.retrieval.corpus import build_document_record
from budgetrag.training.sft_dataset import (
    SFTDatasetExampleError,
    TokenizedSFTDatasetExample,
    iter_tokenized_sft_dataset,
)
from budgetrag.training.sft_jsonl import (
    SFTTrajectoryJsonlError,
    write_sft_trajectories_jsonl,
)
from budgetrag.training.sft_schema import (
    CanonicalSFTTrajectory,
    SFTSource,
    SFTSplit,
)
from budgetrag.training.sft_tokenization import IGNORE_INDEX
from budgetrag.trajectories.schema import Trajectory


class FakeChatTemplateTokenizer:
    eos_token_id = 99

    def __init__(self) -> None:
        self.call_count = 0

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        return_dict: bool,
    ) -> object:
        self.call_count += 1
        if add_generation_prompt:
            return [10, 11, 12]
        return [10, 11, 12, 20, 21, self.eos_token_id, 30]


class SFTDatasetTest(unittest.TestCase):
    def setUp(self) -> None:
        document = build_document_record(
            "Ed Wood",
            ["Ed Wood was an American filmmaker."],
        )
        self.index = BM25Index([document])

    def build_trajectory(
        self,
        sample_id: str,
        *,
        search_count: int,
        split: SFTSplit = SFTSplit.TRAIN,
    ) -> CanonicalSFTTrajectory:
        source = SFTSource(
            sample_id=sample_id,
            split=split,
            builder="heuristic_gold_v1",
            data_revision="fixed-revision",
            prompt_version="react_agent_v1",
        )
        trajectory = Trajectory(
            sample_id=sample_id,
            top_k=1,
            initial_state=EpisodeState.start(
                "Who was Ed Wood?",
                max_search_calls=max(1, search_count),
            ),
        )
        for index in range(search_count):
            search_text = serialize_action(SearchAction(f"Ed Wood query {index}"))
            trajectory = trajectory.append(
                step_from_text(
                    trajectory.current_state,
                    search_text,
                    self.index,
                    top_k=1,
                )
            )
        answer_text = serialize_action(AnswerAction("American filmmaker", ()))
        trajectory = trajectory.append(
            step_from_text(
                trajectory.current_state,
                answer_text,
                self.index,
                top_k=1,
            )
        )
        return CanonicalSFTTrajectory(source, trajectory)

    def test_streams_trajectories_then_steps_in_stable_order(self) -> None:
        trajectories = (
            self.build_trajectory("train-001", search_count=0),
            self.build_trajectory("train-002", search_count=2),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            write_sft_trajectories_jsonl(path, trajectories)
            tokenizer = FakeChatTemplateTokenizer()

            loaded = tuple(
                iter_tokenized_sft_dataset(
                    path,
                    tokenizer,
                    expected_split=SFTSplit.TRAIN,
                    max_length=16,
                )
            )

        self.assertEqual(len(loaded), 4)
        self.assertEqual(
            [(item.line_number, item.sample_id, item.step_number) for item in loaded],
            [
                (1, "train-001", 1),
                (2, "train-002", 1),
                (2, "train-002", 2),
                (2, "train-002", 3),
            ],
        )
        self.assertEqual(
            [item.trajectory_step_count for item in loaded],
            [1, 3, 3, 3],
        )
        self.assertEqual(
            [item.trajectory_id for item in loaded],
            [trajectories[0].trajectory_id] + [trajectories[1].trajectory_id] * 3,
        )
        self.assertEqual(tokenizer.call_count, 8)

    def test_is_lazy_and_preserves_assistant_only_labels(self) -> None:
        trajectory = self.build_trajectory("train-001", search_count=1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            write_sft_trajectories_jsonl(path, (trajectory,))
            tokenizer = FakeChatTemplateTokenizer()
            iterator = iter_tokenized_sft_dataset(
                path,
                tokenizer,
                expected_split=SFTSplit.TRAIN,
                max_length=16,
            )

            self.assertEqual(tokenizer.call_count, 0)
            first = next(iterator)
            self.assertEqual(tokenizer.call_count, 2)

        self.assertIsInstance(first, TokenizedSFTDatasetExample)
        self.assertEqual(first.input_ids, (10, 11, 12, 20, 21, 99, 30))
        self.assertEqual(
            first.labels,
            (IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 20, 21, 99, IGNORE_INDEX),
        )
        features = first.to_model_features()
        features["input_ids"][0] = -1
        self.assertEqual(first.input_ids[0], 10)

    def test_reports_jsonl_line_and_action_when_tokenization_fails(self) -> None:
        trajectories = (
            self.build_trajectory("train-001", search_count=0),
            self.build_trajectory("train-002", search_count=1),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            write_sft_trajectories_jsonl(path, trajectories)
            iterator = iter_tokenized_sft_dataset(
                path,
                FakeChatTemplateTokenizer(),
                expected_split=SFTSplit.TRAIN,
                max_length=6,
            )

            with self.assertRaises(SFTDatasetExampleError) as context:
                next(iterator)

        self.assertEqual(context.exception.line_number, 1)
        self.assertEqual(context.exception.sample_id, "train-001")
        self.assertEqual(context.exception.step_number, 1)
        self.assertIn("silent truncation is forbidden", str(context.exception))

    def test_expected_split_and_arguments_fail_strictly(self) -> None:
        validation = self.build_trajectory(
            "validation-001",
            search_count=0,
            split=SFTSplit.VALIDATION,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "validation.jsonl"
            write_sft_trajectories_jsonl(path, (validation,))
            tokenizer = FakeChatTemplateTokenizer()

            with self.assertRaises(SFTTrajectoryJsonlError):
                tuple(
                    iter_tokenized_sft_dataset(
                        path,
                        tokenizer,
                        expected_split=SFTSplit.TRAIN,
                        max_length=16,
                    )
                )
            with self.assertRaises(TypeError):
                tuple(
                    iter_tokenized_sft_dataset(
                        path,
                        tokenizer,
                        expected_split="train",  # type: ignore[arg-type]
                        max_length=16,
                    )
                )
            with self.assertRaises(ValueError):
                tuple(
                    iter_tokenized_sft_dataset(
                        path,
                        tokenizer,
                        expected_split=SFTSplit.VALIDATION,
                        max_length=0,
                    )
                )

        self.assertEqual(tokenizer.call_count, 0)


if __name__ == "__main__":
    unittest.main()
