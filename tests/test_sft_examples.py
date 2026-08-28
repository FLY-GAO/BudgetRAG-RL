import unittest

from budgetrag.environment.actions import AnswerAction, SearchAction, serialize_action
from budgetrag.environment.episode import EpisodeState
from budgetrag.environment.loop import step_from_text
from budgetrag.retrieval.bm25 import BM25Index
from budgetrag.retrieval.corpus import build_document_record
from budgetrag.training.sft_examples import (
    SFTDecisionExample,
    expand_sft_decision_examples,
)
from budgetrag.training.sft_schema import (
    CanonicalSFTTrajectory,
    SFTSource,
    SFTSplit,
)
from budgetrag.trajectories.schema import Trajectory


class SFTDecisionExampleTest(unittest.TestCase):
    def setUp(self) -> None:
        document = build_document_record(
            "Ed Wood",
            ["Ed Wood was an American filmmaker."],
        )
        self.index = BM25Index([document])
        self.source = SFTSource(
            sample_id="train-sample-001",
            split=SFTSplit.TRAIN,
            builder="heuristic_gold_v1",
            data_revision="hotpotqa-revision",
            prompt_version="react_agent_v1",
        )

    def build_two_search_trajectory(self) -> CanonicalSFTTrajectory:
        trajectory = Trajectory(
            sample_id=self.source.sample_id,
            top_k=1,
            initial_state=EpisodeState.start(
                "Who was Ed Wood?",
                max_search_calls=2,
            ),
        )
        for query in ("Ed Wood", "Ed Wood American filmmaker"):
            search_text = serialize_action(SearchAction(query))
            trajectory = trajectory.append(
                step_from_text(
                    trajectory.current_state,
                    search_text,
                    self.index,
                    top_k=trajectory.top_k,
                )
            )

        evidence_id = sorted(trajectory.current_state.seen_evidence_ids)[0]
        answer_text = serialize_action(
            AnswerAction("An American filmmaker", (evidence_id,))
        )
        trajectory = trajectory.append(
            step_from_text(
                trajectory.current_state,
                answer_text,
                self.index,
                top_k=trajectory.top_k,
            )
        )
        return CanonicalSFTTrajectory(self.source, trajectory)

    def test_expands_one_example_per_action_without_future_leakage(self) -> None:
        canonical = self.build_two_search_trajectory()

        examples = expand_sft_decision_examples(canonical)

        self.assertEqual(len(examples), 3)
        self.assertEqual(
            [len(example.trajectory_prefix.steps) for example in examples],
            [0, 1, 2],
        )
        self.assertEqual(
            [example.action for example in examples],
            [step.action for step in canonical.trajectory.steps],
        )
        self.assertFalse(any(example.trajectory_prefix.is_terminated for example in examples))

    def test_messages_show_only_evidence_available_before_target(self) -> None:
        examples = expand_sft_decision_examples(
            self.build_two_search_trajectory()
        )

        first_user_message = examples[0].messages[1]["content"]
        second_user_message = examples[1].messages[1]["content"]
        third_user_message = examples[2].messages[1]["content"]

        self.assertIn("Retrieved evidence:\n(none)", first_user_message)
        self.assertIn("Search 1 query: Ed Wood", second_user_message)
        self.assertNotIn("Search 2 query:", second_user_message)
        self.assertIn("Search 2 query: Ed Wood American filmmaker", third_user_message)

    def test_target_reuses_action_serializer_and_inherits_source(self) -> None:
        canonical = self.build_two_search_trajectory()
        examples = expand_sft_decision_examples(canonical)

        for step_number, example in enumerate(examples, start=1):
            self.assertIs(example.source, canonical.source)
            self.assertEqual(
                example.target_action,
                {
                    "role": "assistant",
                    "content": serialize_action(example.action),
                },
            )
            self.assertEqual(
                example.example_id,
                f"sftex:v1:{canonical.trajectory_id}:step:{step_number}",
            )

    def test_expansion_is_deterministic_and_returns_fresh_messages(self) -> None:
        canonical = self.build_two_search_trajectory()
        first = expand_sft_decision_examples(canonical)
        second = expand_sft_decision_examples(canonical)

        self.assertEqual(first, second)
        changed_messages = first[0].messages
        changed_messages[1]["content"] = "tampered"
        self.assertNotEqual(first[0].messages[1]["content"], "tampered")

    def test_zero_search_answer_produces_one_initial_state_example(self) -> None:
        trajectory = Trajectory(
            sample_id=self.source.sample_id,
            top_k=1,
            initial_state=EpisodeState.start("What is two plus three?", 1),
        )
        answer_text = serialize_action(AnswerAction("5", ()))
        trajectory = trajectory.append(
            step_from_text(
                trajectory.current_state,
                answer_text,
                self.index,
                top_k=trajectory.top_k,
            )
        )
        canonical = CanonicalSFTTrajectory(self.source, trajectory)

        examples = expand_sft_decision_examples(canonical)

        self.assertEqual(len(examples), 1)
        self.assertEqual(examples[0].trajectory_prefix.steps, ())
        self.assertEqual(examples[0].target_action["content"], answer_text)

    def test_rejects_invalid_parent_and_step_number(self) -> None:
        canonical = self.build_two_search_trajectory()

        with self.assertRaises(TypeError):
            expand_sft_decision_examples("not canonical")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            SFTDecisionExample(canonical, True)
        with self.assertRaises(ValueError):
            SFTDecisionExample(canonical, 0)
        with self.assertRaises(ValueError):
            SFTDecisionExample(canonical, 4)


if __name__ == "__main__":
    unittest.main()
