import json
import unittest
from collections.abc import Sequence

from budgetrag.agents.prompting import ChatMessage
from budgetrag.agents.qwen import GenerationResult
from budgetrag.agents.runner import (
    AgentLoopStopReason,
    run_agent_loop,
)
from budgetrag.environment.episode import EpisodeState, TerminationReason
from budgetrag.environment.loop import StepOutcome, step_from_text
from budgetrag.retrieval.bm25 import BM25Index
from budgetrag.retrieval.corpus import build_sample_documents
from budgetrag.trajectories.schema import Trajectory


class FakeGenerator:
    """按固定顺序返回Action，隔离真实模型的不确定性和GPU依赖。"""

    def __init__(self, generations: list[GenerationResult]) -> None:
        self._generations = iter(generations)
        self.calls: list[tuple[list[ChatMessage], int]] = []

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_new_tokens: int,
    ) -> GenerationResult:
        self.calls.append((list(messages), max_new_tokens))
        return next(self._generations)


class RunAgentLoopTest(unittest.TestCase):
    def setUp(self) -> None:
        self.documents = build_sample_documents(
            ["Johnny Galecki", "Distractor"],
            [
                [
                    "Johnny Galecki appeared in Roseanne.",
                    "He also starred in The Big Bang Theory.",
                ],
                ["This unrelated paragraph is only a distractor."],
            ],
        )
        self.index = BM25Index(self.documents)
        self.evidence_id = self.documents[0]["sentences"][0]["evidence_id"]

    def build_trajectory(self, *, max_search_calls: int = 2) -> Trajectory:
        state = EpisodeState.start(
            "Who appeared in Roseanne and The Big Bang Theory?",
            max_search_calls,
        )
        return Trajectory("sample-001", 1, state)

    def test_search_then_answer_uses_updated_prompt_and_accumulates_tokens(self) -> None:
        search_text = json.dumps(
            {"action": "search", "query": "Roseanne Big Bang Theory actor"},
            separators=(",", ":"),
        )
        answer_text = json.dumps(
            {
                "action": "answer",
                "answer": "Johnny Galecki",
                "evidence": [self.evidence_id],
            },
            separators=(",", ":"),
        )
        generator = FakeGenerator(
            [
                GenerationResult(search_text, 100, 12),
                GenerationResult(answer_text, 180, 18),
            ]
        )

        result = run_agent_loop(
            self.build_trajectory(),
            self.index,
            generator,
            max_steps=4,
            max_new_tokens=64,
        )

        self.assertEqual(
            result.stop_reason,
            AgentLoopStopReason.ENVIRONMENT_TERMINATED,
        )
        self.assertEqual(
            [step.outcome for step in result.trajectory.steps],
            [StepOutcome.SEARCHED, StepOutcome.ANSWERED],
        )
        self.assertEqual(
            result.trajectory.current_state.termination_reason,
            TerminationReason.ANSWERED,
        )
        self.assertEqual(result.trajectory.current_state.final_answer, "Johnny Galecki")
        self.assertEqual(result.total_input_tokens, 280)
        self.assertEqual(result.total_generated_tokens, 30)
        self.assertEqual(result.total_tokens, 310)
        self.assertEqual(len(generator.calls), 2)
        self.assertTrue(all(call[1] == 64 for call in generator.calls))

        # 第二轮Prompt必须包含第一轮Observation，否则模型无法基于新证据回答。
        second_user_prompt = generator.calls[1][0][1]["content"]
        self.assertIn("Roseanne Big Bang Theory actor", second_user_prompt)
        self.assertIn(f"evidence_id={self.evidence_id}", second_user_prompt)
        self.assertIn("Johnny Galecki appeared in Roseanne.", second_user_prompt)
        self.assertNotIn("doc_id=", second_user_prompt)

    def test_invalid_action_terminates_without_requesting_another_generation(self) -> None:
        generator = FakeGenerator([GenerationResult("not json", 90, 2)])

        result = run_agent_loop(
            self.build_trajectory(),
            self.index,
            generator,
            max_steps=4,
            max_new_tokens=64,
        )

        self.assertEqual(len(generator.calls), 1)
        self.assertEqual(result.trajectory.steps[0].outcome, StepOutcome.INVALID_ACTION)
        self.assertEqual(
            result.trajectory.current_state.termination_reason,
            TerminationReason.INVALID_ACTION,
        )
        self.assertEqual(
            result.stop_reason,
            AgentLoopStopReason.ENVIRONMENT_TERMINATED,
        )

    def test_search_without_budget_is_recorded_as_environment_termination(self) -> None:
        generator = FakeGenerator(
            [
                GenerationResult(
                    '{"action":"search","query":"another search"}',
                    80,
                    8,
                )
            ]
        )

        result = run_agent_loop(
            self.build_trajectory(max_search_calls=0),
            self.index,
            generator,
            max_steps=4,
            max_new_tokens=64,
        )

        self.assertEqual(
            result.trajectory.steps[0].outcome,
            StepOutcome.SEARCH_BUDGET_EXCEEDED,
        )
        self.assertEqual(
            result.trajectory.current_state.termination_reason,
            TerminationReason.SEARCH_BUDGET_EXCEEDED,
        )

    def test_max_steps_stops_an_active_trajectory(self) -> None:
        generator = FakeGenerator(
            [
                GenerationResult(
                    '{"action":"search","query":"Roseanne actor"}',
                    100,
                    10,
                )
            ]
        )

        result = run_agent_loop(
            self.build_trajectory(max_search_calls=3),
            self.index,
            generator,
            max_steps=1,
            max_new_tokens=64,
        )

        self.assertEqual(result.stop_reason, AgentLoopStopReason.MAX_STEPS_REACHED)
        self.assertFalse(result.trajectory.is_terminated)
        self.assertEqual(len(result.trajectory.steps), 1)

    def test_rejects_non_initial_trajectory_and_invalid_limits(self) -> None:
        initial = self.build_trajectory()
        first_step = step_from_text(
            initial.current_state,
            '{"action":"search","query":"Roseanne actor"}',
            self.index,
            top_k=1,
        )
        non_initial = initial.append(first_step)
        generator = FakeGenerator([])

        with self.assertRaisesRegex(ValueError, "clean initial trajectory"):
            run_agent_loop(
                non_initial,
                self.index,
                generator,
                max_steps=4,
                max_new_tokens=64,
            )
        with self.assertRaisesRegex(ValueError, "max_steps must be positive"):
            run_agent_loop(
                initial,
                self.index,
                generator,
                max_steps=0,
                max_new_tokens=64,
            )
        with self.assertRaisesRegex(ValueError, "max_new_tokens must be positive"):
            run_agent_loop(
                initial,
                self.index,
                generator,
                max_steps=4,
                max_new_tokens=0,
            )


if __name__ == "__main__":
    unittest.main()
