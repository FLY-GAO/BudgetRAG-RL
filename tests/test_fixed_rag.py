import unittest
from collections.abc import Sequence

from budgetrag.agents.prompting import ChatMessage
from budgetrag.agents.qwen import GenerationResult
from budgetrag.baselines.fixed_rag import (
    FIXED_RAG_PROMPT_VERSION,
    FixedRAGConfig,
    FixedRAGPredictionErrorCode,
    run_fixed_rag,
)
from budgetrag.retrieval.bm25 import SearchResult
from budgetrag.retrieval.corpus import build_document_record


class FakeRetriever:
    def __init__(self, results: Sequence[SearchResult]) -> None:
        self.results = list(results)
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, top_k: int) -> list[SearchResult]:
        self.calls.append((query, top_k))
        return self.results[:top_k]


class FakeGenerator:
    def __init__(
        self,
        result: GenerationResult,
        *,
        text_token_count: int = 24,
    ) -> None:
        self.result = result
        self.text_token_count = text_token_count
        self.calls: list[tuple[list[ChatMessage], int]] = []
        self.counted_texts: list[str] = []

    def count_text_tokens(self, text: str) -> int:
        self.counted_texts.append(text)
        return self.text_token_count

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_new_tokens: int,
    ) -> GenerationResult:
        self.calls.append((list(messages), max_new_tokens))
        return self.result


def make_search_result(
    title: str,
    sentences: Sequence[str],
    *,
    rank: int = 1,
    score: float = 2.5,
) -> SearchResult:
    return {
        "rank": rank,
        "score": score,
        "document": build_document_record(title, sentences),
    }


class FixedRAGTest(unittest.TestCase):
    def test_uses_original_question_for_exactly_one_retrieval(self) -> None:
        question = "  Who wrote Hamlet?  "
        retriever = FakeRetriever(
            [make_search_result("Hamlet", ["Hamlet was written by Shakespeare."])]
        )
        generator = FakeGenerator(GenerationResult("William Shakespeare", 90, 3))

        result = run_fixed_rag(
            "sample-001",
            question,
            retriever,
            generator,
            config=FixedRAGConfig(top_k=1, max_new_tokens=16),
        )

        self.assertEqual(retriever.calls, [("Who wrote Hamlet?", 1)])
        self.assertEqual(result.observation.query, "Who wrote Hamlet?")
        self.assertEqual(result.search_call_count, 1)
        self.assertEqual(result.retrieved_context_token_count, 24)
        self.assertEqual(len(generator.counted_texts), 1)
        self.assertIn("Hamlet was written", generator.counted_texts[0])
        self.assertEqual(len(generator.calls), 1)
        self.assertEqual(generator.calls[0][1], 16)

    def test_prompt_contains_only_top_k_retrieved_observation(self) -> None:
        question = "Who wrote Hamlet?"
        selected = make_search_result(
            "Hamlet",
            ["Hamlet is a tragedy written by William Shakespeare."],
        )
        not_retrieved = make_search_result(
            "Unretrieved secret document",
            ["This candidate must not enter the model prompt."],
            rank=2,
            score=1.0,
        )
        retriever = FakeRetriever([selected, not_retrieved])
        generator = FakeGenerator(GenerationResult("William Shakespeare", 90, 3))

        run_fixed_rag(
            "sample-boundary",
            question,
            retriever,
            generator,
            config=FixedRAGConfig(top_k=1),
        )
        messages = generator.calls[0][0]
        combined = "\n".join(message["content"] for message in messages)

        self.assertIn("Title: Hamlet", combined)
        self.assertIn("William Shakespeare", combined)
        self.assertNotIn(selected["document"]["doc_id"], combined)
        self.assertNotIn(
            selected["document"]["sentences"][0]["evidence_id"],
            combined,
        )
        self.assertNotIn("Unretrieved secret document", combined)
        self.assertNotIn("Unretrieved secret document", generator.counted_texts[0])
        self.assertNotIn("gold answer", combined.lower())
        self.assertNotIn("supporting facts", combined.lower())
        self.assertNotIn("BM25 score", combined)

    def test_result_records_retrieval_prediction_and_cost_without_gold(self) -> None:
        retriever = FakeRetriever(
            [
                make_search_result(
                    "Hamlet",
                    [
                        "Hamlet is a tragedy.",
                        "It was written by William Shakespeare.",
                    ],
                )
            ]
        )
        config = FixedRAGConfig(top_k=3, max_new_tokens=8)
        result = run_fixed_rag(
            "sample-002",
            "Who wrote Hamlet?",
            retriever,
            FakeGenerator(
                GenerationResult("  William Shakespeare \n", 88, 4),
                text_token_count=31,
            ),
            config=config,
        )
        payload = result.to_payload()

        self.assertTrue(result.is_valid)
        self.assertEqual(result.predicted_answer, "William Shakespeare")
        self.assertEqual(result.normalized_answer, "william shakespeare")
        self.assertEqual(result.retrieved_document_count, 1)
        self.assertEqual(result.retrieved_sentence_count, 2)
        self.assertEqual(result.retrieved_context_token_count, 31)
        self.assertEqual(result.total_token_count, 92)
        self.assertEqual(payload["method"], "fixed_rag")
        self.assertEqual(payload["retrieval"]["search_calls"], 1)
        self.assertEqual(
            payload["retrieval"]["documents"][0]["doc_id"],
            retriever.results[0]["document"]["doc_id"],
        )
        self.assertEqual(
            payload["retrieval"]["documents"][0]["sentences"][0]["evidence_id"],
            retriever.results[0]["document"]["sentences"][0]["evidence_id"],
        )
        self.assertEqual(payload["token_usage"]["retrieved_context"], 31)
        self.assertEqual(payload["token_usage"]["total"], 92)
        self.assertEqual(payload["config"]["prompt_version"], FIXED_RAG_PROMPT_VERSION)
        self.assertNotIn("gold_answer", payload)
        self.assertNotIn("metrics", payload)

    def test_empty_output_is_traceable_but_keeps_retrieval(self) -> None:
        retriever = FakeRetriever(
            [make_search_result("Hamlet", ["Hamlet is a tragedy."])]
        )
        result = run_fixed_rag(
            "sample-empty",
            "Who wrote Hamlet?",
            retriever,
            FakeGenerator(GenerationResult(" \n", 70, 1)),
            config=FixedRAGConfig(top_k=1),
        )

        self.assertFalse(result.is_valid)
        self.assertEqual(result.error_code, FixedRAGPredictionErrorCode.EMPTY_OUTPUT)
        self.assertEqual(result.retrieved_document_count, 1)
        self.assertIsNone(result.predicted_answer)

    def test_empty_retrieval_has_zero_retrieved_context_tokens(self) -> None:
        generator = FakeGenerator(GenerationResult("William Shakespeare", 60, 3))

        result = run_fixed_rag(
            "sample-no-documents",
            "Who wrote Hamlet?",
            FakeRetriever([]),
            generator,
            config=FixedRAGConfig(top_k=1),
        )

        self.assertEqual(result.retrieved_document_count, 0)
        self.assertEqual(result.retrieved_context_token_count, 0)
        self.assertEqual(generator.counted_texts, [])
        self.assertIn("(no documents retrieved)", generator.calls[0][0][1]["content"])

    def test_rejects_invalid_input_and_inconsistent_generation_count(self) -> None:
        retriever = FakeRetriever([])
        generator = FakeGenerator(GenerationResult("unused", 1, 1))

        with self.assertRaisesRegex(ValueError, "question must be a non-empty"):
            run_fixed_rag(
                "sample-003",
                " ",
                retriever,
                generator,
                config=FixedRAGConfig(),
            )
        with self.assertRaisesRegex(ValueError, "top_k must be positive"):
            FixedRAGConfig(top_k=0)
        with self.assertRaisesRegex(ValueError, "must not exceed"):
            run_fixed_rag(
                "sample-limit",
                "Who wrote Hamlet?",
                retriever,
                FakeGenerator(GenerationResult("answer", 10, 5)),
                config=FixedRAGConfig(max_new_tokens=4),
            )
        nonempty_retriever = FakeRetriever(
            [make_search_result("Hamlet", ["Hamlet is a tragedy."])]
        )
        with self.assertRaisesRegex(TypeError, "must return an integer"):
            run_fixed_rag(
                "sample-invalid-count-type",
                "Who wrote Hamlet?",
                nonempty_retriever,
                FakeGenerator(
                    GenerationResult("answer", 10, 1),
                    text_token_count=True,
                ),
                config=FixedRAGConfig(top_k=1),
            )
        with self.assertRaisesRegex(ValueError, "must not exceed input_token_count"):
            run_fixed_rag(
                "sample-invalid-count-range",
                "Who wrote Hamlet?",
                nonempty_retriever,
                FakeGenerator(
                    GenerationResult("answer", 10, 1),
                    text_token_count=11,
                ),
                config=FixedRAGConfig(top_k=1),
            )
        self.assertEqual(generator.calls, [])


if __name__ == "__main__":
    unittest.main()
