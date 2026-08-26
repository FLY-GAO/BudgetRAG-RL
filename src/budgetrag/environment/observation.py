"""把Retriever结果转换为Agent可见、可追溯的只读Observation。"""

from dataclasses import dataclass
from math import isfinite
from typing import Sequence

from budgetrag.environment.actions import SearchAction
from budgetrag.retrieval.bm25 import SearchResult


@dataclass(frozen=True, slots=True)
class ObservedSentence:
    """Observation中一条保留原文和稳定ID的句子。"""

    sent_id: int
    evidence_id: str
    text: str

    def __post_init__(self) -> None:
        if isinstance(self.sent_id, bool) or not isinstance(self.sent_id, int):
            raise TypeError("sent_id must be an integer.")
        if self.sent_id < 0:
            raise ValueError("sent_id must not be negative.")
        if not isinstance(self.evidence_id, str) or not self.evidence_id.strip():
            raise ValueError("evidence_id must be a non-empty string.")
        if not isinstance(self.text, str):
            raise TypeError("text must be a string.")


@dataclass(frozen=True, slots=True)
class ObservedDocument:
    """一次Search返回的段落及其全部可引用句子。"""

    rank: int
    score: float
    doc_id: str
    title: str
    sentences: tuple[ObservedSentence, ...]

    def __post_init__(self) -> None:
        if isinstance(self.rank, bool) or not isinstance(self.rank, int):
            raise TypeError("rank must be an integer.")
        if self.rank <= 0:
            raise ValueError("rank must be positive.")
        if isinstance(self.score, bool) or not isinstance(self.score, (int, float)):
            raise TypeError("score must be a number.")
        if not isfinite(self.score):
            raise ValueError("score must be finite.")
        if not isinstance(self.doc_id, str) or not self.doc_id.strip():
            raise ValueError("doc_id must be a non-empty string.")
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError("title must be a non-empty string.")
        if not isinstance(self.sentences, tuple) or not self.sentences:
            raise ValueError("sentences must be a non-empty tuple.")
        sentence_ids = [sentence.sent_id for sentence in self.sentences]
        if sentence_ids != list(range(len(self.sentences))):
            raise ValueError("sentence IDs must be contiguous and start at zero.")


@dataclass(frozen=True, slots=True)
class SearchObservation:
    """一次合法Search执行后返回给Agent的完整只读结果。

    Observation保留BM25排名和分数供轨迹诊断，但不暴露Retriever内部使用的
    ``index_text``，也不包含Question、Answer或Supporting Facts。后续Prompt
    Renderer可以只选择标题、稳定ID和原始句子展示给模型。
    """

    query: str
    documents: tuple[ObservedDocument, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.query, str) or not self.query.strip():
            raise ValueError("query must be a non-empty string.")
        object.__setattr__(self, "query", self.query.strip())
        if not isinstance(self.documents, tuple):
            raise TypeError("documents must be a tuple.")

        ranks = [document.rank for document in self.documents]
        if ranks != list(range(1, len(self.documents) + 1)):
            raise ValueError("document ranks must be contiguous and start at one.")

        doc_ids = [document.doc_id for document in self.documents]
        if len(doc_ids) != len(set(doc_ids)):
            raise ValueError("document IDs must be unique within one observation.")

        evidence_ids = [
            sentence.evidence_id
            for document in self.documents
            for sentence in document.sentences
        ]
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("evidence IDs must be unique within one observation.")

    @property
    def evidence_ids(self) -> frozenset[str]:
        """返回本次Observation中Agent真正可见的Evidence ID集合。"""
        return frozenset(
            sentence.evidence_id
            for document in self.documents
            for sentence in document.sentences
        )


def build_search_observation(
    action: SearchAction,
    search_results: Sequence[SearchResult],
) -> SearchObservation:
    """把可信SearchAction和BM25结果复制成不可变Observation。

    这里刻意逐字段复制，而不直接保存Retriever的嵌套字典：这样后续代码不能
    通过修改Observation反向污染索引记录，同时也明确限制Agent可见的数据。
    """
    if not isinstance(action, SearchAction):
        raise TypeError("action must be a SearchAction.")

    observed_documents = tuple(
        ObservedDocument(
            rank=result["rank"],
            score=float(result["score"]),
            doc_id=result["document"]["doc_id"],
            title=result["document"]["title"],
            sentences=tuple(
                ObservedSentence(
                    sent_id=sentence["sent_id"],
                    evidence_id=sentence["evidence_id"],
                    text=sentence["text"],
                )
                for sentence in result["document"]["sentences"]
            ),
        )
        for result in search_results
    )
    return SearchObservation(query=action.query, documents=observed_documents)
