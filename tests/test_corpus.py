import json
import unittest

from budgetrag.retrieval.corpus import (
    build_document_record,
    build_sample_documents,
)


class BuildDocumentRecordTest(unittest.TestCase):
    def setUp(self) -> None:
        # 使用已经人工检查过的 HotpotQA 真实段落，测试和数据理解保持一致。
        self.title = "Scott Derrickson"
        self.sentences = [
            "Scott Derrickson (born July 16, 1966) is an American director, "
            "screenwriter and producer.",
            " He lives in Los Angeles, California.",
        ]

    def test_builds_sentence_level_evidence_ids(self) -> None:
        record = build_document_record(self.title, self.sentences)

        self.assertTrue(record["doc_id"].startswith("hpqa:v1:"))
        self.assertEqual(len(record["doc_id"].removeprefix("hpqa:v1:")), 20)
        self.assertEqual(record["sentences"][0]["sent_id"], 0)
        self.assertEqual(
            record["sentences"][1]["evidence_id"],
            f"{record['doc_id']}:sent:1",
        )
        self.assertEqual(record["sentences"][1]["text"], self.sentences[1])

    def test_is_deterministic_and_json_serializable(self) -> None:
        first = build_document_record(self.title, self.sentences)
        second = build_document_record(self.title, tuple(self.sentences))

        self.assertEqual(first, second)
        # 固定期望值用于发现不兼容的 ID 规则变更，保护已保存轨迹的可回放性。
        self.assertEqual(first["doc_id"], "hpqa:v1:41f9fa70f5667317f6cc")
        json.dumps(first, ensure_ascii=False)

    def test_content_change_produces_a_different_doc_id(self) -> None:
        original = build_document_record(self.title, self.sentences)
        changed = build_document_record(
            self.title,
            [*self.sentences, "A newly added sentence."],
        )

        self.assertNotEqual(original["doc_id"], changed["doc_id"])

    def test_index_text_keeps_title_and_cleans_joining_whitespace(self) -> None:
        record = build_document_record(self.title, self.sentences)

        self.assertEqual(
            record["index_text"],
            f"{self.title}\n{self.sentences[0]} He lives in Los Angeles, California.",
        )

    def test_rejects_invalid_input(self) -> None:
        with self.assertRaises(ValueError):
            build_document_record("", self.sentences)
        with self.assertRaises(ValueError):
            build_document_record(self.title, [])
        with self.assertRaises(ValueError):
            build_document_record(self.title, ["valid", 3])  # type: ignore[list-item]


class BuildSampleDocumentsTest(unittest.TestCase):
    def setUp(self) -> None:
        # 这三个标题来自同一条真实样本，特意保留容易混淆的人物和电影标题。
        self.titles = ["Ed Wood (film)", "Scott Derrickson", "Ed Wood"]
        self.sentence_groups = [
            ["Ed Wood is a 1994 American biographical film."],
            ["Scott Derrickson is an American director."],
            ["Edward Davis Wood Jr. was an American filmmaker."],
        ]

    def test_builds_ordered_unique_documents(self) -> None:
        documents = build_sample_documents(self.titles, self.sentence_groups)

        self.assertEqual(
            [document["title"] for document in documents],
            self.titles,
        )
        self.assertEqual(len({document["doc_id"] for document in documents}), 3)
        self.assertNotEqual(documents[0]["doc_id"], documents[2]["doc_id"])

    def test_rejects_misaligned_context_columns(self) -> None:
        with self.assertRaises(ValueError):
            build_sample_documents(self.titles, self.sentence_groups[:2])

    def test_rejects_duplicate_titles_within_one_sample(self) -> None:
        with self.assertRaises(ValueError):
            build_sample_documents(
                ["Ed Wood", "Ed Wood"],
                [["First version."], ["Second version."]],
            )


if __name__ == "__main__":
    unittest.main()
