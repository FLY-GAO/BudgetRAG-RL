import unittest
from dataclasses import FrozenInstanceError

from budgetrag.environment.actions import (
    AnswerAction,
    SearchAction,
    serialize_action,
)


class SearchActionTest(unittest.TestCase):
    def test_builds_normalized_immutable_action(self) -> None:
        action = SearchAction("  Scott Derrickson nationality  ")

        self.assertEqual(action.action, "search")
        self.assertEqual(action.query, "Scott Derrickson nationality")
        with self.assertRaises(FrozenInstanceError):
            action.query = "changed"  # type: ignore[misc]

    def test_rejects_non_string_or_empty_query(self) -> None:
        with self.assertRaises(TypeError):
            SearchAction(3)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            SearchAction("   ")


class AnswerActionTest(unittest.TestCase):
    def test_allows_empty_evidence_for_no_search_answer(self) -> None:
        action = AnswerAction("  American  ", ())

        self.assertEqual(action.answer, "American")
        self.assertEqual(action.evidence, ())

    def test_keeps_structurally_valid_unknown_evidence_id(self) -> None:
        # ID 是否真实、是否已被 Agent 看到属于 Environment 的语义检查。
        action = AnswerAction("American", ("hpqa:v1:fake:sent:0",))

        self.assertEqual(action.evidence, ("hpqa:v1:fake:sent:0",))

    def test_rejects_invalid_answer_and_evidence_container(self) -> None:
        with self.assertRaises(ValueError):
            AnswerAction("  ", ())
        with self.assertRaises(TypeError):
            AnswerAction("American", [])  # type: ignore[arg-type]

    def test_rejects_invalid_evidence_items(self) -> None:
        with self.assertRaises(TypeError):
            AnswerAction("American", (3,))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            AnswerAction("American", ("  ",))


class SerializeActionTest(unittest.TestCase):
    def test_serializes_search_action_deterministically(self) -> None:
        self.assertEqual(
            serialize_action(SearchAction("Ed Wood")),
            '{"action":"search","query":"Ed Wood"}',
        )

    def test_serializes_answer_evidence_as_json_array(self) -> None:
        action = AnswerAction(
            "American",
            ("hpqa:v1:abc:sent:0", "hpqa:v1:def:sent:2"),
        )

        self.assertEqual(
            serialize_action(action),
            '{"action":"answer","answer":"American",'
            '"evidence":["hpqa:v1:abc:sent:0","hpqa:v1:def:sent:2"]}',
        )

    def test_rejects_unknown_internal_objects(self) -> None:
        with self.assertRaises(TypeError):
            serialize_action({"action": "search"})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
