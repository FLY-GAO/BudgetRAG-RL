"""轻量 BM25 Retriever 使用的确定性分词与排序逻辑。"""

import re
from collections import Counter
from collections.abc import Sequence
from math import log
from typing import TypedDict

from budgetrag.retrieval.corpus import DocumentRecord


# ``[^\W_]`` 在 Unicode 模式下匹配字母或数字，但排除下划线；标点和连字符
# 作为边界，使 ``Wood's``、``cost-aware`` 能分别匹配 ``Wood``、``cost``。
_TOKEN_PATTERN = re.compile(r"[^\W_]+", flags=re.UNICODE)
DEFAULT_K1 = 1.5
DEFAULT_B = 0.75


class SearchResult(TypedDict):
    """一条带排名和BM25分数的检索结果。"""

    rank: int
    score: float
    document: DocumentRecord


def tokenize(text: str) -> list[str]:
    """将英文为主的 Query 或段落转换为 BM25 使用的 Token 列表。

    同一函数必须同时用于语料和 Query，保证大小写、标点和 Unicode 字符的
    处理完全一致。第一版只做 Unicode 字母/数字提取与 ``casefold``，暂不做
    停用词删除、词干还原或同义词扩展，避免把 Retriever 复杂度提前放大。
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    return [match.group(0).casefold() for match in _TOKEN_PATTERN.finditer(text)]


class BM25Index:
    """为单道题的少量候选段落建立内存BM25索引。

    第一版索引面向HotpotQA Distractor的按题候选池，不适合直接扩展到
    FullWiki。构造时预计算每篇文档的词频、文档频率和平均长度；查询时只需
    套用BM25公式并排序。Query中的重复Token会先去重，避免Agent通过机械
    重复关键词放大分数。
    """

    def __init__(
        self,
        documents: Sequence[DocumentRecord],
        *,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
    ) -> None:
        if not documents:
            raise ValueError("documents must not be empty.")
        if k1 <= 0:
            raise ValueError("k1 must be greater than zero.")
        if not 0 <= b <= 1:
            raise ValueError("b must be between zero and one.")

        document_values = list(documents)
        doc_ids = [document["doc_id"] for document in document_values]
        if len(doc_ids) != len(set(doc_ids)):
            raise ValueError("document doc_ids must be unique.")

        tokenized_documents = [
            tokenize(document["index_text"]) for document in document_values
        ]
        if any(not tokens for tokens in tokenized_documents):
            raise ValueError("every document must contain at least one token.")

        self._documents = document_values
        self._term_frequencies = [
            Counter(tokens) for tokens in tokenized_documents
        ]
        self._document_lengths = [len(tokens) for tokens in tokenized_documents]
        self._average_document_length = sum(self._document_lengths) / len(
            self._document_lengths
        )
        self._k1 = k1
        self._b = b

        # 文档频率只关心“某词是否出现在该文档”，所以每篇先转成set去重。
        document_frequencies: Counter[str] = Counter()
        for tokens in tokenized_documents:
            document_frequencies.update(set(tokens))
        document_count = len(document_values)
        self._inverse_document_frequencies = {
            term: log(1 + (document_count - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequencies.items()
        }

    def scores(self, query: str) -> list[float]:
        """按索引原始文档顺序返回Query对每篇文档的BM25分数。"""
        query_tokens = tokenize(query)
        if not query_tokens:
            raise ValueError("query must contain at least one token.")

        # dict保持首次出现顺序，同时消除重复词，防止关键词重复放大得分。
        unique_query_tokens = dict.fromkeys(query_tokens)
        scores: list[float] = []
        for term_frequency, document_length in zip(
            self._term_frequencies,
            self._document_lengths,
            strict=True,
        ):
            score = 0.0
            length_normalization = 1 - self._b + self._b * (
                document_length / self._average_document_length
            )
            for term in unique_query_tokens:
                frequency = term_frequency.get(term, 0)
                if frequency == 0:
                    continue
                denominator = frequency + self._k1 * length_normalization
                score += self._inverse_document_frequencies[term] * (
                    frequency * (self._k1 + 1) / denominator
                )
            scores.append(score)
        return scores

    def search(self, query: str, top_k: int) -> list[SearchResult]:
        """返回BM25分数最高的Top-K段落，并保证并列结果确定。"""
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        scored_documents = zip(
            self.scores(query),
            self._documents,
            strict=True,
        )
        # 分数相同时按稳定doc_id排序，避免结果依赖输入顺序或Python实现细节。
        ranked_documents = sorted(
            scored_documents,
            key=lambda item: (-item[0], item[1]["doc_id"]),
        )[:top_k]
        return [
            {
                "rank": rank,
                "score": score,
                "document": document,
            }
            for rank, (score, document) in enumerate(ranked_documents, start=1)
        ]
