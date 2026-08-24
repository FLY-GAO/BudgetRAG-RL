import unittest

from budgetrag.evaluation.answer_metrics import (
    answer_f1_score,
    exact_match_score,
    normalize_answer,
)


class NormalizeAnswerTest(unittest.TestCase):
    """验证大小写、冠词、标点和空白的标准化规则。"""

    def test_normalizes_surface_format_differences(self) -> None:
        cases = {
            "  The Statue of Liberty!  ": "statue of liberty",
            "An apple, a pear, and THE orange.": "apple pear and orange",
            "multiple\tspaces\nand lines": "multiple spaces and lines",
            "New-York": "newyork",
            "the": "",
        }

        for raw_answer, expected in cases.items():
            with self.subTest(raw_answer=raw_answer):
                self.assertEqual(normalize_answer(raw_answer), expected)

    def test_rejects_non_string_input(self) -> None:
        with self.assertRaisesRegex(TypeError, "string"):
            normalize_answer(None)  # type: ignore[arg-type]


class ExactMatchScoreTest(unittest.TestCase):
    """验证 EM 忽略表面格式，但不会放宽答案含义。"""

    def test_accepts_equivalent_normalized_answers(self) -> None:
        self.assertTrue(exact_match_score("The Eiffel Tower.", "eiffel tower"))
        self.assertTrue(exact_match_score(" YES! ", "yes"))
        self.assertTrue(exact_match_score("New-York", "newyork"))

    def test_rejects_different_answers(self) -> None:
        self.assertFalse(exact_match_score("Ed Wood", "Edward Wood"))
        self.assertFalse(exact_match_score("New York", "newyork"))


class AnswerF1ScoreTest(unittest.TestCase):
    """验证 Token 重叠、重复词、空答案和类别答案的 F1 行为。"""

    def test_returns_one_for_equivalent_answers(self) -> None:
        self.assertEqual(
            answer_f1_score("The Eiffel Tower.", "eiffel tower"),
            (1.0, 1.0, 1.0),
        )

    def test_scores_partial_token_overlap(self) -> None:
        f1, precision, recall = answer_f1_score(
            "eiffel tower paris",
            "eiffel tower",
        )

        self.assertAlmostEqual(precision, 2 / 3)
        self.assertAlmostEqual(recall, 1.0)
        self.assertAlmostEqual(f1, 0.8)

    def test_counts_repeated_tokens_as_a_multiset(self) -> None:
        f1, precision, recall = answer_f1_score(
            "red red blue",
            "red blue blue",
        )

        self.assertAlmostEqual(precision, 2 / 3)
        self.assertAlmostEqual(recall, 2 / 3)
        self.assertAlmostEqual(f1, 2 / 3)

    def test_returns_zero_without_token_overlap(self) -> None:
        self.assertEqual(
            answer_f1_score("Ed Wood", "James Cameron"),
            (0.0, 0.0, 0.0),
        )
        self.assertEqual(answer_f1_score("", ""), (0.0, 0.0, 0.0))

    def test_treats_yes_no_and_noanswer_as_categories(self) -> None:
        self.assertEqual(answer_f1_score("YES!", "yes"), (1.0, 1.0, 1.0))
        self.assertEqual(answer_f1_score("yes indeed", "yes"), (0.0, 0.0, 0.0))
        self.assertEqual(answer_f1_score("no", "yes"), (0.0, 0.0, 0.0))
        self.assertEqual(answer_f1_score("an answer", "noanswer"), (0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
