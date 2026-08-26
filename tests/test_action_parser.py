import unittest

from budgetrag.environment.action_parser import (
    ActionParseErrorCode,
    parse_action,
)
from budgetrag.environment.actions import AnswerAction, SearchAction


class ParseActionTest(unittest.TestCase):
    def assert_parse_error(
        self,
        raw_text: str,
        expected_code: ActionParseErrorCode,
    ) -> None:
        result = parse_action(raw_text)

        self.assertFalse(result.is_valid)
        self.assertIsNone(result.action)
        self.assertIsNotNone(result.error)
        assert result.error is not None
        self.assertEqual(result.error.code, expected_code)
        self.assertTrue(result.error.message)

    def test_parses_and_normalizes_search_action(self) -> None:
        result = parse_action(
            '{"action":"search","query":"  Scott Derrickson nationality  "}'
        )

        self.assertTrue(result.is_valid)
        self.assertEqual(
            result.action,
            SearchAction("Scott Derrickson nationality"),
        )
        self.assertIsNone(result.error)

    def test_parses_answer_with_empty_evidence(self) -> None:
        result = parse_action(
            '{"action":"answer","answer":"American","evidence":[]}'
        )

        self.assertEqual(result.action, AnswerAction("American", ()))

    def test_keeps_unknown_evidence_for_environment_validation(self) -> None:
        result = parse_action(
            '{"action":"answer","answer":"American",'
            '"evidence":["hpqa:v1:fake:sent:0"]}'
        )

        self.assertEqual(
            result.action,
            AnswerAction("American", ("hpqa:v1:fake:sent:0",)),
        )

    def test_rejects_invalid_json_and_markdown_wrapper(self) -> None:
        cases = [
            "{'action':'search','query':'Ed Wood'}",
            '```json\n{"action":"search","query":"Ed Wood"}\n```',
            '{"action":"search","query":NaN}',
        ]
        for raw_text in cases:
            with self.subTest(raw_text=raw_text):
                self.assert_parse_error(
                    raw_text,
                    ActionParseErrorCode.INVALID_JSON,
                )

    def test_rejects_duplicate_json_fields(self) -> None:
        self.assert_parse_error(
            '{"action":"search","query":"Ed Wood","query":"Scott"}',
            ActionParseErrorCode.DUPLICATE_KEY,
        )

    def test_requires_top_level_json_object(self) -> None:
        for raw_text in ['["search"]', '"search"', "null"]:
            with self.subTest(raw_text=raw_text):
                self.assert_parse_error(
                    raw_text,
                    ActionParseErrorCode.TOP_LEVEL_NOT_OBJECT,
                )

    def test_requires_string_known_action(self) -> None:
        cases = [
            ('{"query":"Ed Wood"}', ActionParseErrorCode.MISSING_ACTION),
            (
                '{"action":3,"query":"Ed Wood"}',
                ActionParseErrorCode.INVALID_ACTION_TYPE,
            ),
            (
                '{"action":"browse","query":"Ed Wood"}',
                ActionParseErrorCode.UNKNOWN_ACTION,
            ),
        ]
        for raw_text, expected_code in cases:
            with self.subTest(raw_text=raw_text):
                self.assert_parse_error(raw_text, expected_code)

    def test_rejects_missing_and_extra_search_fields(self) -> None:
        self.assert_parse_error(
            '{"action":"search"}',
            ActionParseErrorCode.MISSING_FIELD,
        )
        self.assert_parse_error(
            '{"action":"search","query":"Ed Wood","top_k":5}',
            ActionParseErrorCode.EXTRA_FIELD,
        )

    def test_rejects_invalid_or_empty_query(self) -> None:
        self.assert_parse_error(
            '{"action":"search","query":3}',
            ActionParseErrorCode.INVALID_FIELD_TYPE,
        )
        self.assert_parse_error(
            '{"action":"search","query":"   "}',
            ActionParseErrorCode.EMPTY_FIELD,
        )

    def test_rejects_missing_extra_invalid_or_empty_answer(self) -> None:
        cases = [
            (
                '{"action":"answer","answer":"American"}',
                ActionParseErrorCode.MISSING_FIELD,
            ),
            (
                '{"action":"answer","answer":"American","evidence":[],'
                '"confidence":1}',
                ActionParseErrorCode.EXTRA_FIELD,
            ),
            (
                '{"action":"answer","answer":3,"evidence":[]}',
                ActionParseErrorCode.INVALID_FIELD_TYPE,
            ),
            (
                '{"action":"answer","answer":" ","evidence":[]}',
                ActionParseErrorCode.EMPTY_FIELD,
            ),
        ]
        for raw_text, expected_code in cases:
            with self.subTest(raw_text=raw_text):
                self.assert_parse_error(raw_text, expected_code)

    def test_rejects_invalid_evidence_container_or_items(self) -> None:
        cases = [
            (
                '{"action":"answer","answer":"American","evidence":"id"}',
                ActionParseErrorCode.INVALID_FIELD_TYPE,
            ),
            (
                '{"action":"answer","answer":"American","evidence":[3]}',
                ActionParseErrorCode.INVALID_FIELD_TYPE,
            ),
            (
                '{"action":"answer","answer":"American","evidence":[" "]}',
                ActionParseErrorCode.EMPTY_FIELD,
            ),
        ]
        for raw_text, expected_code in cases:
            with self.subTest(raw_text=raw_text):
                self.assert_parse_error(raw_text, expected_code)

    def test_rejects_non_string_programmer_input(self) -> None:
        with self.assertRaises(TypeError):
            parse_action({"action": "search"})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
