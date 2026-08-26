import unittest

from budgetrag.agents.prompting import (
    AGENT_SYSTEM_PROMPT,
    render_agent_messages,
)
from budgetrag.environment.episode import EpisodeState
from budgetrag.environment.loop import step_from_text
from budgetrag.retrieval.bm25 import BM25Index
from budgetrag.retrieval.corpus import build_document_record
from budgetrag.trajectories.schema import Trajectory


class RenderAgentMessagesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.document = build_document_record(
            "Scott Derrickson",
            [
                "Scott Derrickson is an American director.",
                "He directed Doctor Strange.",
            ],
        )
        self.index = BM25Index([self.document])
        self.initial_trajectory = Trajectory(
            sample_id="sample-001",
            top_k=1,
            initial_state=EpisodeState.start(
                "Were Scott Derrickson and Ed Wood of the same nationality?",
                max_search_calls=2,
            ),
        )

    def build_searched_trajectory(self) -> Trajectory:
        step = step_from_text(
            self.initial_trajectory.current_state,
            '{"action":"search","query":"Scott Derrickson nationality"}',
            self.index,
            top_k=1,
        )
        return self.initial_trajectory.append(step)

    def test_renders_initial_state_and_strict_action_protocol(self) -> None:
        messages = render_agent_messages(self.initial_trajectory)

        self.assertEqual(
            [message["role"] for message in messages],
            ["system", "user"],
        )
        self.assertEqual(messages[0]["content"], AGENT_SYSTEM_PROMPT)
        self.assertIn(
            '{"action":"search","query":"a focused search query"}',
            messages[0]["content"],
        )
        self.assertIn(
            "Copy the complete evidence_id, including its :sent:<number> suffix.",
            messages[0]["content"],
        )
        self.assertIn("Remaining search budget: 2", messages[1]["content"])
        self.assertIn("Search history:\n(none)", messages[1]["content"])
        self.assertIn("Retrieved evidence:\n(none)", messages[1]["content"])

    def test_renders_only_visible_observation_fields_after_search(self) -> None:
        messages = render_agent_messages(self.build_searched_trajectory())
        user_prompt = messages[1]["content"]
        first_sentence = self.document["sentences"][0]

        self.assertIn("Current step: 1", user_prompt)
        self.assertIn("Search calls used: 1", user_prompt)
        self.assertIn("Remaining search budget: 1", user_prompt)
        self.assertIn("1. Scott Derrickson nationality", user_prompt)
        self.assertIn('Document 1: title="Scott Derrickson"', user_prompt)
        self.assertIn(
            f'evidence_id={first_sentence["evidence_id"]} '
            f'| text={first_sentence["text"]}',
            user_prompt,
        )
        # doc_id仍保存在Observation/Trajectory中用于追踪，但不再暴露给模型。
        self.assertNotIn("doc_id=", user_prompt)
        self.assertNotIn("index_text", user_prompt)
        self.assertNotIn("supporting_facts", user_prompt.lower())
        self.assertNotIn("gold answer", user_prompt.lower())

    def test_same_trajectory_produces_identical_messages(self) -> None:
        trajectory = self.build_searched_trajectory()

        self.assertEqual(
            render_agent_messages(trajectory),
            render_agent_messages(trajectory),
        )

    def test_zero_budget_prompt_requires_answer_without_auto_terminating(self) -> None:
        trajectory = Trajectory(
            "sample-zero-budget",
            1,
            EpisodeState.start("What is the answer?", max_search_calls=0),
        )

        messages = render_agent_messages(trajectory)

        self.assertFalse(trajectory.is_terminated)
        self.assertIn("Remaining search budget: 0", messages[1]["content"])
        self.assertIn(
            "If Remaining search budget is 0, you must use the answer action.",
            messages[0]["content"],
        )

    def test_rejects_terminated_trajectory(self) -> None:
        answer_step = step_from_text(
            self.initial_trajectory.current_state,
            '{"action":"answer","answer":"yes","evidence":[]}',
            self.index,
            top_k=1,
        )
        terminated = self.initial_trajectory.append(answer_step)

        with self.assertRaisesRegex(ValueError, "terminated trajectory"):
            render_agent_messages(terminated)


if __name__ == "__main__":
    unittest.main()
