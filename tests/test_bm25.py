import unittest

from budgetrag.retrieval.bm25 import BM25Index, tokenize
from budgetrag.retrieval.corpus import build_document_record


class TokenizeTest(unittest.TestCase):
    def test_normalizes_case_and_punctuation(self) -> None:
        self.assertEqual(
            tokenize("Scott DERRICKSON, an American director."),
            ["scott", "derrickson", "an", "american", "director"],
        )

    def test_splits_apostrophes_hyphens_and_underscores(self) -> None:
        self.assertEqual(
            tokenize("Wood's cost-aware_film"),
            ["wood", "s", "cost", "aware", "film"],
        )

    def test_keeps_unicode_letters_and_numbers(self) -> None:
        self.assertEqual(
            tokenize("Édgar Ramírez starred in 2014."),
            ["édgar", "ramírez", "starred", "in", "2014"],
        )

    def test_returns_empty_list_without_words(self) -> None:
        self.assertEqual(tokenize("... -- ___"), [])

    def test_rejects_non_string_input(self) -> None:
        with self.assertRaises(TypeError):
            tokenize(3)  # type: ignore[arg-type]


class BM25IndexTest(unittest.TestCase):
    def setUp(self) -> None:
        self.short_person = build_document_record(
            "Ed Wood",
            ["Ed Wood was an American filmmaker."],
        )
        self.long_film = build_document_record(
            "Ed Wood (film)",
            [
                "Ed Wood is a 1994 American biographical period comedy drama "
                "film directed and produced by Tim Burton and starring Johnny Depp."
            ],
        )
        self.unrelated = build_document_record(
            "Scott Derrickson",
            ["Scott Derrickson is an American director."],
        )

    def test_ranks_short_focused_document_above_long_document(self) -> None:
        index = BM25Index([self.long_film, self.short_person, self.unrelated])

        results = index.search("Ed Wood American", top_k=2)

        self.assertEqual(results[0]["document"]["title"], "Ed Wood")
        self.assertEqual(results[0]["rank"], 1)
        self.assertGreater(results[0]["score"], results[1]["score"])

    def test_rare_term_changes_the_ranking(self) -> None:
        index = BM25Index([self.long_film, self.short_person, self.unrelated])

        results = index.search("filmmaker", top_k=1)

        self.assertEqual(results[0]["document"]["title"], "Ed Wood")
        self.assertGreater(results[0]["score"], 0.0)

    def test_repeated_query_tokens_do_not_inflate_score(self) -> None:
        index = BM25Index([self.short_person, self.unrelated])

        once = index.scores("american")
        repeated = index.scores("american american american")

        self.assertEqual(once, repeated)

    def test_term_frequency_gain_saturates(self) -> None:
        documents = [
            build_document_record("One", ["target"]),
            build_document_record("Two", ["target target"]),
            build_document_record("Three", ["target target target"]),
        ]
        # 暂时关闭长度归一化，只观察TF从1到2、再从2到3的边际收益。
        first, second, third = BM25Index(documents, b=0).scores("target")

        self.assertGreater(second, first)
        self.assertGreater(third, second)
        self.assertGreater(second - first, third - second)

    def test_uses_doc_id_to_break_score_ties(self) -> None:
        index = BM25Index([self.short_person, self.unrelated])

        results = index.search("unmatched", top_k=2)

        self.assertEqual(
            [result["document"]["doc_id"] for result in results],
            sorted([self.short_person["doc_id"], self.unrelated["doc_id"]]),
        )
        self.assertEqual([result["score"] for result in results], [0.0, 0.0])

    def test_limits_top_k_to_available_documents(self) -> None:
        index = BM25Index([self.short_person, self.unrelated])

        self.assertEqual(len(index.search("american", top_k=5)), 2)

    def test_rejects_invalid_index_and_query_parameters(self) -> None:
        with self.assertRaises(ValueError):
            BM25Index([])
        with self.assertRaises(ValueError):
            BM25Index([self.short_person], k1=0)
        with self.assertRaises(ValueError):
            BM25Index([self.short_person], b=1.1)

        index = BM25Index([self.short_person])
        with self.assertRaises(ValueError):
            index.search("...", top_k=1)
        with self.assertRaises(ValueError):
            index.search("american", top_k=0)


if __name__ == "__main__":
    unittest.main()
