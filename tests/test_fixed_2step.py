import json
import unittest
from collections.abc import Sequence

from budgetrag.agents.prompting import ChatMessage
from budgetrag.agents.qwen import GenerationResult
from budgetrag.baselines.fixed_2step import (
    FIXED_2STEP_ANSWER_PROMPT_VERSION,
    FIXED_2STEP_QUERY_PROMPT_VERSION,
    Fixed2ContextDocument,
    Fixed2QueryErrorCode,
    Fixed2QueryParseResult,
    Fixed2StepErrorCode,
    Fixed2StepConfig,
    merge_fixed_2step_observations,
    parse_fixed_2step_query,
    render_fixed_2step_answer_messages,
    render_fixed_2step_context,
    render_fixed_2step_query_messages,
    run_fixed_2step,
)
from budgetrag.baselines.fixed_rag import FIXED_RAG_SYSTEM_PROMPT
from budgetrag.environment.action_parser import ActionParseErrorCode
from budgetrag.environment.actions import SearchAction
from budgetrag.environment.observation import build_search_observation
from budgetrag.retrieval.bm25 import SearchResult
from budgetrag.retrieval.corpus import build_document_record


def make_observation(query: str = "What nationality was the director?"):
    result: SearchResult = {
        "rank": 1,
        "score": 3.5,
        "document": build_document_record(
            "Ed Wood (film)",
            [
                "Ed Wood is a 1994 biographical film.",
                "It was directed by Tim Burton.",
            ],
        ),
    }
    return build_search_observation(SearchAction(query), [result])


def make_multi_document_observation(
    query: str,
    documents: list[tuple[str, list[str], float]],
):
    results: list[SearchResult] = []
    for rank, (title, sentences, score) in enumerate(documents, start=1):
        results.append(
            {
                "rank": rank,
                "score": score,
                "document": build_document_record(title, sentences),
            }
        )
    return build_search_observation(SearchAction(query), results)


def make_search_results(
    documents: list[tuple[str, list[str], float]],
) -> list[SearchResult]:
    return [
        {
            "rank": rank,
            "score": score,
            "document": build_document_record(title, sentences),
        }
        for rank, (title, sentences, score) in enumerate(documents, start=1)
    ]


class FakeFixed2Retriever:
    def __init__(
        self,
        results_by_query: dict[str, list[SearchResult]],
        events: list[str],
    ) -> None:
        self.results_by_query = results_by_query
        self.events = events
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, top_k: int) -> list[SearchResult]:
        self.events.append(f"search:{query}")
        self.calls.append((query, top_k))
        return self.results_by_query[query][:top_k]


class FakeFixed2Generator:
    def __init__(
        self,
        generations: list[GenerationResult],
        context_token_counts: list[int],
        events: list[str],
    ) -> None:
        self.generations = generations
        self.context_token_counts = context_token_counts
        self.events = events
        self.calls: list[tuple[list[ChatMessage], int]] = []
        self.counted_texts: list[str] = []

    def count_text_tokens(self, text: str) -> int:
        self.events.append("count_context")
        self.counted_texts.append(text)
        return self.context_token_counts[len(self.counted_texts) - 1]

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_new_tokens: int,
    ) -> GenerationResult:
        call_number = len(self.calls) + 1
        self.events.append(f"generate:{call_number}")
        self.calls.append((list(messages), max_new_tokens))
        return self.generations[call_number - 1]


class Fixed2StepQueryTest(unittest.TestCase):
    def test_prompt_exposes_only_question_and_first_search_context(self) -> None:
        question = "What nationality was the director?"
        observation = make_observation(question)

        messages = render_fixed_2step_query_messages(question, observation)
        combined = "\n".join(message["content"] for message in messages)

        self.assertEqual(FIXED_2STEP_QUERY_PROMPT_VERSION, "fixed_2step_query_v3")
        self.assertEqual([message["role"] for message in messages], ["system", "user"])
        self.assertIn(question, combined)
        self.assertIn("Title: Ed Wood (film)", combined)
        self.assertIn("directed by Tim Burton", combined)
        self.assertIn('"action":"search"', combined)
        self.assertIn("Do not answer", combined)
        self.assertIn("plain, unquoted search", combined)
        self.assertIn('"query":"Example Movie cast"', combined)
        self.assertIn("strict JSON parser", combined)
        self.assertNotIn(observation.documents[0].doc_id, combined)
        self.assertNotIn(observation.documents[0].sentences[0].evidence_id, combined)
        self.assertNotIn("3.5", combined)
        self.assertNotIn("supporting facts", combined.lower())

    def test_prompt_requires_first_search_to_use_original_question(self) -> None:
        with self.assertRaisesRegex(ValueError, "must equal the original question"):
            render_fixed_2step_query_messages(
                "What nationality was the director?",
                make_observation("Tim Burton nationality"),
            )

    def test_valid_search_json_becomes_second_search_action(self) -> None:
        result = parse_fixed_2step_query(
            '{"action":"search","query":"Tim Burton nationality"}'
        )

        self.assertTrue(result.is_valid)
        self.assertEqual(result.action, SearchAction("Tim Burton nationality"))
        self.assertIsNone(result.error_code)

    def test_duplicate_original_query_is_not_silently_repaired(self) -> None:
        result = parse_fixed_2step_query(
            '{"action":"search","query":"What nationality was the director?"}'
        )

        # 重复 Query 是可观测的模型行为；完整 Baseline 仍会执行并单独统计它。
        self.assertTrue(result.is_valid)
        self.assertEqual(
            result.action,
            SearchAction("What nationality was the director?"),
        )

    def test_generic_parser_error_keeps_its_detailed_code(self) -> None:
        result = parse_fixed_2step_query(
            '```json\n{"action":"search","query":"Tim Burton"}\n```'
        )

        self.assertFalse(result.is_valid)
        self.assertEqual(result.error_code, Fixed2QueryErrorCode.ACTION_PARSE_ERROR)
        self.assertIsNotNone(result.action_parse_error)
        self.assertEqual(
            result.action_parse_error.code,
            ActionParseErrorCode.INVALID_JSON,
        )

    def test_answer_action_is_valid_json_but_invalid_in_query_phase(self) -> None:
        result = parse_fixed_2step_query(
            '{"action":"answer","answer":"American","evidence":[]}'
        )

        self.assertFalse(result.is_valid)
        self.assertEqual(result.error_code, Fixed2QueryErrorCode.ANSWER_NOT_ALLOWED)
        self.assertIsNone(result.action_parse_error)

    def test_parse_result_rejects_mixed_or_incomplete_states(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not contain error"):
            Fixed2QueryParseResult(
                action=SearchAction("Tim Burton nationality"),
                error_code=Fixed2QueryErrorCode.ANSWER_NOT_ALLOWED,
                error_message="contradictory state",
            )
        with self.assertRaisesRegex(ValueError, "complete error details"):
            Fixed2QueryParseResult(
                error_code=Fixed2QueryErrorCode.ANSWER_NOT_ALLOWED,
            )


class Fixed2StepObservationMergeTest(unittest.TestCase):
    def test_disjoint_results_keep_search_then_rank_order(self) -> None:
        first = make_multi_document_observation(
            "What nationality was the director?",
            [
                ("Ed Wood (film)", ["It was directed by Tim Burton."], 5.0),
                ("Ed Wood", ["Ed Wood was an American filmmaker."], 3.0),
            ],
        )
        second = make_multi_document_observation(
            "Tim Burton nationality",
            [
                ("Tim Burton", ["Tim Burton is an American filmmaker."], 8.0),
                ("Burbank", ["Burbank is a city in California."], 2.0),
            ],
        )

        merged = merge_fixed_2step_observations(first, second)

        self.assertEqual(
            [item.document.title for item in merged.documents],
            ["Ed Wood (film)", "Ed Wood", "Tim Burton", "Burbank"],
        )
        self.assertEqual(
            [item.search_number for item in merged.documents],
            [1, 1, 2, 2],
        )
        self.assertEqual(
            [item.document.rank for item in merged.documents],
            [1, 2, 1, 2],
        )
        self.assertEqual(merged.unique_document_count, 4)
        self.assertEqual(merged.duplicate_document_count, 0)

    def test_overlap_keeps_first_occurrence_and_records_duplicate(self) -> None:
        shared_title = "Tim Burton"
        shared_sentences = ["Tim Burton is an American filmmaker."]
        first = make_multi_document_observation(
            "What nationality was the director?",
            [
                ("Ed Wood (film)", ["It was directed by Tim Burton."], 6.0),
                (shared_title, shared_sentences, 1.0),
            ],
        )
        second = make_multi_document_observation(
            "Tim Burton nationality",
            [
                (shared_title, shared_sentences, 9.0),
                ("American people", ["Americans are citizens of the US."], 2.0),
            ],
        )

        merged = merge_fixed_2step_observations(first, second)
        shared_id = first.documents[1].doc_id

        self.assertEqual(
            [item.document.title for item in merged.documents],
            ["Ed Wood (film)", "Tim Burton", "American people"],
        )
        self.assertEqual(merged.duplicate_document_ids, (shared_id,))
        self.assertIs(merged.documents[1].document, first.documents[1])
        self.assertEqual(merged.documents[1].document.score, 1.0)
        self.assertEqual(merged.documents[2].search_number, 2)

    def test_repeating_the_same_observation_does_not_duplicate_context(self) -> None:
        observation = make_multi_document_observation(
            "What nationality was the director?",
            [
                ("Ed Wood (film)", ["It was directed by Tim Burton."], 5.0),
                ("Tim Burton", ["Tim Burton is an American filmmaker."], 4.0),
            ],
        )

        merged = merge_fixed_2step_observations(observation, observation)

        self.assertEqual(merged.unique_document_count, 2)
        self.assertEqual(merged.duplicate_document_count, 2)
        self.assertTrue(
            all(item.search_number == 1 for item in merged.documents)
        )

    def test_empty_results_produce_empty_merged_context(self) -> None:
        first = build_search_observation(SearchAction("question"), [])
        second = build_search_observation(SearchAction("focused query"), [])

        merged = merge_fixed_2step_observations(first, second)

        self.assertEqual(merged.documents, ())
        self.assertEqual(merged.duplicate_document_ids, ())

    def test_rejects_invalid_inputs_and_invalid_context_document(self) -> None:
        observation = make_observation()
        with self.assertRaisesRegex(TypeError, "first_observation"):
            merge_fixed_2step_observations("not an observation", observation)
        with self.assertRaisesRegex(TypeError, "second_observation"):
            merge_fixed_2step_observations(observation, None)
        with self.assertRaisesRegex(ValueError, "search_number"):
            Fixed2ContextDocument(3, observation.documents[0])


class Fixed2StepAnswerPromptTest(unittest.TestCase):
    def test_context_shows_source_rank_and_first_seen_document_once(self) -> None:
        shared_title = "Tim Burton"
        shared_sentences = ["Tim Burton is an American filmmaker."]
        first = make_multi_document_observation(
            "What nationality was the director?",
            [
                ("Ed Wood (film)", ["It was directed by Tim Burton."], 6.0),
                (shared_title, shared_sentences, 1.0),
            ],
        )
        second = make_multi_document_observation(
            "Tim Burton nationality",
            [
                (shared_title, shared_sentences, 9.0),
                ("American people", ["Americans are citizens of the US."], 2.0),
            ],
        )

        context = render_fixed_2step_context(
            merge_fixed_2step_observations(first, second)
        )

        self.assertIn("[Search 1, Document 1]", context)
        self.assertIn("[Search 1, Document 2]", context)
        self.assertIn("[Search 2, Document 2]", context)
        self.assertNotIn("[Search 2, Document 1]", context)
        self.assertEqual(context.count("Title: Tim Burton"), 1)

    def test_answer_messages_reuse_reader_instruction_and_hide_internal_data(self) -> None:
        question = "What nationality was the director?"
        first = make_observation(question)
        second = make_multi_document_observation(
            "Tim Burton nationality",
            [("Tim Burton", ["Tim Burton is an American filmmaker."], 8.25)],
        )

        messages = render_fixed_2step_answer_messages(question, first, second)
        combined = "\n".join(message["content"] for message in messages)

        self.assertEqual(FIXED_2STEP_ANSWER_PROMPT_VERSION, "fixed_2step_qa_v1")
        self.assertEqual([message["role"] for message in messages], ["system", "user"])
        self.assertEqual(messages[0]["content"], FIXED_RAG_SYSTEM_PROMPT)
        self.assertIn(question, combined)
        self.assertIn("1. What nationality was the director?", combined)
        self.assertIn("2. Tim Burton nationality", combined)
        self.assertIn("Title: Ed Wood (film)", combined)
        self.assertIn("Title: Tim Burton", combined)
        self.assertNotIn(first.documents[0].doc_id, combined)
        self.assertNotIn(first.documents[0].sentences[0].evidence_id, combined)
        self.assertNotIn("8.25", combined)
        self.assertNotIn("supporting facts", combined.lower())
        self.assertNotIn("gold answer", combined.lower())

    def test_empty_results_have_stable_placeholder(self) -> None:
        first = build_search_observation(SearchAction("question"), [])
        second = build_search_observation(SearchAction("focused query"), [])

        messages = render_fixed_2step_answer_messages(
            "question",
            first,
            second,
        )

        self.assertIn("(no documents retrieved)", messages[1]["content"])

    def test_answer_prompt_is_deterministic_and_checks_input_boundary(self) -> None:
        question = "What nationality was the director?"
        first = make_observation(question)
        second = make_observation("Tim Burton nationality")

        first_render = render_fixed_2step_answer_messages(question, first, second)
        second_render = render_fixed_2step_answer_messages(question, first, second)

        self.assertEqual(first_render, second_render)
        with self.assertRaisesRegex(ValueError, "non-empty"):
            render_fixed_2step_answer_messages(" ", first, second)
        with self.assertRaisesRegex(ValueError, "must equal the original question"):
            render_fixed_2step_answer_messages("different question", first, second)
        with self.assertRaisesRegex(TypeError, "merged_context"):
            render_fixed_2step_context("not a merged context")


class Fixed2StepSuccessPathTest(unittest.TestCase):
    def test_runs_two_searches_and_two_generations_in_exact_order(self) -> None:
        question = "What nationality was the director?"
        second_query = "Tim Burton nationality"
        events: list[str] = []
        retriever = FakeFixed2Retriever(
            {
                question: make_search_results(
                    [
                        (
                            "Ed Wood (film)",
                            ["It was directed by Tim Burton."],
                            6.0,
                        )
                    ]
                ),
                second_query: make_search_results(
                    [
                        (
                            "Tim Burton",
                            ["Tim Burton is an American filmmaker."],
                            8.0,
                        )
                    ]
                ),
            },
            events,
        )
        generator = FakeFixed2Generator(
            [
                GenerationResult(
                    '{"action":"search","query":"Tim Burton nationality"}',
                    80,
                    10,
                ),
                GenerationResult("  American  ", 140, 3),
            ],
            [11, 23],
            events,
        )
        config = Fixed2StepConfig(
            top_k=1,
            query_max_new_tokens=16,
            answer_max_new_tokens=8,
        )

        result = run_fixed_2step(
            "sample-001",
            question,
            retriever,
            generator,
            config=config,
        )

        self.assertEqual(
            events,
            [
                f"search:{question}",
                "count_context",
                "generate:1",
                f"search:{second_query}",
                "count_context",
                "generate:2",
            ],
        )
        self.assertEqual(
            retriever.calls,
            [(question, 1), (second_query, 1)],
        )
        self.assertEqual([call[1] for call in generator.calls], [16, 8])
        first_messages = "\n".join(
            message["content"] for message in generator.calls[0][0]
        )
        answer_messages = "\n".join(
            message["content"] for message in generator.calls[1][0]
        )
        self.assertNotIn("Title: Tim Burton", first_messages)
        self.assertIn("Title: Ed Wood (film)", answer_messages)
        self.assertIn("Title: Tim Burton", answer_messages)
        self.assertTrue(result.is_valid)
        self.assertEqual(result.predicted_answer, "American")
        self.assertEqual(result.normalized_answer, "american")
        self.assertEqual(result.search_call_count, 2)
        self.assertEqual(result.retrieved_document_count, 2)
        self.assertEqual(result.unique_document_count, 2)
        self.assertEqual(result.duplicate_document_count, 0)
        self.assertEqual(result.retrieved_context_token_count, 34)
        self.assertEqual(result.input_token_count, 220)
        self.assertEqual(result.generated_token_count, 13)
        self.assertEqual(result.total_token_count, 233)
        self.assertFalse(result.is_duplicate_query)
        self.assertEqual(
            config.to_payload()["retriever"]["fixed_search_calls"],
            2,
        )
        payload = result.to_payload()
        self.assertEqual(payload["method"], "fixed_2step_rag")
        self.assertEqual(payload["retrieval"]["search_calls"], 2)
        self.assertEqual(
            payload["retrieval"]["merged_context"]["documents"],
            [
                {
                    "search_number": 1,
                    "doc_id": result.first_observation.documents[0].doc_id,
                    "rank": 1,
                },
                {
                    "search_number": 2,
                    "doc_id": result.second_observation.documents[0].doc_id,
                    "rank": 1,
                },
            ],
        )
        self.assertEqual(payload["token_usage"]["retrieved_context"]["total"], 34)
        self.assertEqual(payload["token_usage"]["total"], 233)
        serialized = json.dumps(payload, allow_nan=False)
        self.assertNotIn("gold", serialized.lower())
        self.assertNotIn("supporting_facts", serialized.lower())

    def test_duplicate_query_and_documents_remain_visible_in_diagnostics(self) -> None:
        question = "What nationality was the director?"
        repeated_query = "WHAT   NATIONALITY WAS THE DIRECTOR?"
        shared_results = make_search_results(
            [("Ed Wood (film)", ["It was directed by Tim Burton."], 5.0)]
        )
        events: list[str] = []
        result = run_fixed_2step(
            "sample-duplicate",
            question,
            FakeFixed2Retriever(
                {
                    question: shared_results,
                    repeated_query: shared_results,
                },
                events,
            ),
            FakeFixed2Generator(
                [
                    GenerationResult(
                        '{"action":"search","query":'
                        '"WHAT   NATIONALITY WAS THE DIRECTOR?"}',
                        50,
                        9,
                    ),
                    GenerationResult("American", 70, 2),
                ],
                [8, 8],
                events,
            ),
            config=Fixed2StepConfig(top_k=1, query_max_new_tokens=12),
        )

        self.assertTrue(result.is_duplicate_query)
        self.assertEqual(result.retrieved_document_count, 2)
        self.assertEqual(result.unique_document_count, 1)
        self.assertEqual(result.duplicate_document_count, 1)

    def test_config_and_cost_invariants_reject_inconsistent_success(self) -> None:
        with self.assertRaisesRegex(ValueError, "top_k must be positive"):
            Fixed2StepConfig(top_k=0)
        with self.assertRaisesRegex(TypeError, "must be an integer"):
            Fixed2StepConfig(query_max_new_tokens=True)

        question = "What nationality was the director?"
        second_query = "Tim Burton nationality"
        events: list[str] = []
        with self.assertRaisesRegex(ValueError, "final context tokens"):
            run_fixed_2step(
                "sample-bad-cost",
                question,
                FakeFixed2Retriever(
                    {
                        question: make_search_results(
                            [("Ed Wood (film)", ["Directed by Tim Burton."], 3.0)]
                        ),
                        second_query: make_search_results(
                            [("Tim Burton", ["Tim Burton is American."], 4.0)]
                        ),
                    },
                    events,
                ),
                FakeFixed2Generator(
                    [
                        GenerationResult(
                            '{"action":"search","query":"Tim Burton nationality"}',
                            20,
                            5,
                        ),
                        GenerationResult("American", 10, 2),
                    ],
                    [8, 11],
                    events,
                ),
                config=Fixed2StepConfig(top_k=1),
            )


class Fixed2StepErrorPathTest(unittest.TestCase):
    def test_malformed_second_query_stops_after_actual_first_search(self) -> None:
        question = "What nationality was the director?"
        events: list[str] = []
        result = run_fixed_2step(
            "sample-invalid-json",
            question,
            FakeFixed2Retriever(
                {
                    question: make_search_results(
                        [("Ed Wood (film)", ["Directed by Tim Burton."], 3.0)]
                    )
                },
                events,
            ),
            FakeFixed2Generator(
                [GenerationResult("not JSON", 50, 3)],
                [8],
                events,
            ),
            config=Fixed2StepConfig(top_k=1),
        )

        self.assertFalse(result.is_valid)
        self.assertEqual(
            result.error_code,
            Fixed2StepErrorCode.SECOND_QUERY_ACTION_PARSE_ERROR,
        )
        self.assertIsNotNone(result.second_query_parse_error)
        self.assertEqual(
            result.second_query_parse_error.code,
            ActionParseErrorCode.INVALID_JSON,
        )
        self.assertEqual(result.search_call_count, 1)
        self.assertIsNone(result.second_query_action)
        self.assertIsNone(result.second_observation)
        self.assertIsNone(result.answer_raw_output)
        self.assertEqual(result.retrieved_context_token_count, 8)
        self.assertEqual(result.total_token_count, 53)
        self.assertIsNone(result.is_duplicate_query)
        self.assertEqual(
            events,
            [f"search:{question}", "count_context", "generate:1"],
        )
        payload = result.to_payload()
        self.assertIsNone(payload["retrieval"]["second"])
        self.assertIsNone(payload["retrieval"]["merged_context"])
        self.assertIsNone(payload["second_query_generation"]["action"])
        self.assertEqual(
            payload["second_query_generation"]["parse_error"]["code"],
            "invalid_json",
        )
        self.assertEqual(
            payload["error"]["code"],
            "second_query_action_parse_error",
        )
        self.assertEqual(payload["token_usage"]["answer_generation"]["total"], 0)

    def test_answer_action_in_query_phase_is_not_treated_as_early_success(self) -> None:
        question = "What nationality was the director?"
        events: list[str] = []
        result = run_fixed_2step(
            "sample-early-answer",
            question,
            FakeFixed2Retriever(
                {
                    question: make_search_results(
                        [("Ed Wood (film)", ["Directed by Tim Burton."], 3.0)]
                    )
                },
                events,
            ),
            FakeFixed2Generator(
                [
                    GenerationResult(
                        '{"action":"answer","answer":"American","evidence":[]}',
                        55,
                        8,
                    )
                ],
                [8],
                events,
            ),
            config=Fixed2StepConfig(top_k=1),
        )

        self.assertFalse(result.is_valid)
        self.assertEqual(
            result.error_code,
            Fixed2StepErrorCode.SECOND_QUERY_ANSWER_NOT_ALLOWED,
        )
        self.assertIsNone(result.second_query_parse_error)
        self.assertEqual(result.search_call_count, 1)
        self.assertIsNone(result.predicted_answer)
        self.assertEqual(len(events), 3)

    def test_empty_final_answer_preserves_two_searches_and_all_cost(self) -> None:
        question = "What nationality was the director?"
        second_query = "Tim Burton nationality"
        events: list[str] = []
        result = run_fixed_2step(
            "sample-empty-answer",
            question,
            FakeFixed2Retriever(
                {
                    question: make_search_results(
                        [("Ed Wood (film)", ["Directed by Tim Burton."], 3.0)]
                    ),
                    second_query: make_search_results(
                        [("Tim Burton", ["Tim Burton is American."], 4.0)]
                    ),
                },
                events,
            ),
            FakeFixed2Generator(
                [
                    GenerationResult(
                        '{"action":"search","query":"Tim Burton nationality"}',
                        50,
                        7,
                    ),
                    GenerationResult(" \n", 90, 1),
                ],
                [8, 15],
                events,
            ),
            config=Fixed2StepConfig(top_k=1),
        )

        self.assertFalse(result.is_valid)
        self.assertEqual(result.error_code, Fixed2StepErrorCode.EMPTY_ANSWER)
        self.assertEqual(result.search_call_count, 2)
        self.assertIsNotNone(result.second_observation)
        self.assertEqual(result.answer_raw_output, " \n")
        self.assertIsNone(result.predicted_answer)
        self.assertEqual(result.retrieved_context_token_count, 23)
        self.assertEqual(result.input_token_count, 140)
        self.assertEqual(result.generated_token_count, 8)
        self.assertEqual(result.total_token_count, 148)
        self.assertEqual(len(events), 6)
        payload = result.to_payload()
        self.assertEqual(payload["retrieval"]["search_calls"], 2)
        self.assertIsNotNone(payload["retrieval"]["second"])
        self.assertEqual(payload["prediction"]["raw_output"], " \n")
        self.assertIsNone(payload["prediction"]["answer"])
        self.assertEqual(payload["error"]["code"], "empty_answer")
        self.assertEqual(payload["token_usage"]["total"], 148)

    def test_retriever_infrastructure_error_is_not_converted_to_model_error(self) -> None:
        question = "What nationality was the director?"
        events: list[str] = []
        with self.assertRaises(KeyError):
            run_fixed_2step(
                "sample-infrastructure-error",
                question,
                FakeFixed2Retriever({}, events),
                FakeFixed2Generator([], [], events),
                config=Fixed2StepConfig(top_k=1),
            )


if __name__ == "__main__":
    unittest.main()
