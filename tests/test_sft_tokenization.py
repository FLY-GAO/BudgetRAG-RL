import unittest

from budgetrag.environment.actions import AnswerAction, serialize_action
from budgetrag.environment.episode import EpisodeState
from budgetrag.environment.loop import step_from_text
from budgetrag.retrieval.bm25 import BM25Index
from budgetrag.retrieval.corpus import build_document_record
from budgetrag.training.sft_examples import SFTDecisionExample
from budgetrag.training.sft_schema import (
    CanonicalSFTTrajectory,
    SFTSource,
    SFTSplit,
)
from budgetrag.training.sft_tokenization import (
    IGNORE_INDEX,
    tokenize_sft_decision_example,
)
from budgetrag.trajectories.schema import Trajectory


class FakeChatTemplateTokenizer:
    eos_token_id = 99

    def __init__(self) -> None:
        self.calls: list[tuple[bool, bool]] = []

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        return_dict: bool,
    ) -> object:
        self.calls.append((add_generation_prompt, return_dict))
        if add_generation_prompt:
            return [10, 11, 12]
        return [10, 11, 12, 20, 21, 99, 30]


def build_decision_example() -> SFTDecisionExample:
    document = build_document_record("Arithmetic", ["Two plus three is five."])
    index = BM25Index([document])
    source = SFTSource(
        sample_id="train-sample-001",
        split=SFTSplit.TRAIN,
        builder="heuristic_gold_v1",
        data_revision="hotpotqa-revision",
        prompt_version="react_agent_v1",
    )
    trajectory = Trajectory(
        sample_id=source.sample_id,
        top_k=1,
        initial_state=EpisodeState.start("What is two plus three?", 1),
    )
    answer_text = serialize_action(AnswerAction("5", ()))
    trajectory = trajectory.append(
        step_from_text(
            trajectory.current_state,
            answer_text,
            index,
            top_k=trajectory.top_k,
        )
    )
    canonical = CanonicalSFTTrajectory(source, trajectory)
    return SFTDecisionExample(canonical, 1)


class SFTTokenizationTest(unittest.TestCase):
    def test_only_action_and_eos_participate_in_loss(self) -> None:
        tokenizer = FakeChatTemplateTokenizer()

        tokenized = tokenize_sft_decision_example(
            build_decision_example(),
            tokenizer,
        )

        self.assertEqual(tokenized.input_ids, (10, 11, 12, 20, 21, 99, 30))
        self.assertEqual(
            tokenized.labels,
            (IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 20, 21, 99, IGNORE_INDEX),
        )
        self.assertEqual(tokenized.attention_mask, (1, 1, 1, 1, 1, 1, 1))
        self.assertEqual(tokenized.prompt_token_count, 3)
        self.assertEqual(tokenized.supervised_token_count, 3)
        self.assertEqual(tokenized.total_token_count, 7)
        self.assertEqual(tokenizer.calls, [(True, False), (False, False)])

    def test_rejects_overlong_example_without_truncating(self) -> None:
        with self.assertRaisesRegex(ValueError, "silent truncation is forbidden"):
            tokenize_sft_decision_example(
                build_decision_example(),
                FakeChatTemplateTokenizer(),
                max_length=6,
            )

    def test_rejects_template_prefix_mismatch(self) -> None:
        class MismatchedTokenizer(FakeChatTemplateTokenizer):
            def apply_chat_template(self, *args: object, **kwargs: object) -> object:
                result = super().apply_chat_template(*args, **kwargs)  # type: ignore[arg-type]
                if kwargs["add_generation_prompt"]:
                    return [1, 2, 3]
                return result

        with self.assertRaisesRegex(ValueError, "do not start"):
            tokenize_sft_decision_example(
                build_decision_example(),
                MismatchedTokenizer(),
            )

    def test_requires_exactly_one_assistant_eos(self) -> None:
        class MissingEOSTokenizer(FakeChatTemplateTokenizer):
            eos_token_id = 404

        with self.assertRaisesRegex(ValueError, "found 0"):
            tokenize_sft_decision_example(
                build_decision_example(),
                MissingEOSTokenizer(),
            )

        class DuplicateEOSTokenizer(FakeChatTemplateTokenizer):
            def apply_chat_template(self, *args: object, **kwargs: object) -> object:
                result = super().apply_chat_template(*args, **kwargs)  # type: ignore[arg-type]
                if not kwargs["add_generation_prompt"]:
                    return [10, 11, 12, 20, self.eos_token_id, self.eos_token_id, 30]
                return result

        with self.assertRaisesRegex(ValueError, "found 2"):
            tokenize_sft_decision_example(
                build_decision_example(),
                DuplicateEOSTokenizer(),
            )

    def test_rejects_batch_encoding_like_and_invalid_arguments(self) -> None:
        class BatchEncodingLikeTokenizer(FakeChatTemplateTokenizer):
            def apply_chat_template(self, *args: object, **kwargs: object) -> object:
                return {"input_ids": [1, 2, 3]}

        with self.assertRaisesRegex(TypeError, "list of token IDs"):
            tokenize_sft_decision_example(
                build_decision_example(),
                BatchEncodingLikeTokenizer(),
            )
        with self.assertRaises(TypeError):
            tokenize_sft_decision_example(  # type: ignore[arg-type]
                "not an example",
                FakeChatTemplateTokenizer(),
            )
        with self.assertRaises(ValueError):
            tokenize_sft_decision_example(
                build_decision_example(),
                FakeChatTemplateTokenizer(),
                max_length=0,
            )


if __name__ == "__main__":
    unittest.main()
