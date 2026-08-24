"""段落级Retriever的Gold文档召回率与句子证据覆盖率。"""

from collections.abc import Iterable
from typing import NamedTuple

from budgetrag.evaluation.evidence_metrics import EvidenceId
from budgetrag.retrieval.corpus import DocumentRecord


class RetrievalScores(NamedTuple):
    """保存单个样本在某个Top-K结果下的Retriever诊断指标。"""

    document_recall: float
    evidence_coverage: float
    all_gold_documents_retrieved: bool
    all_gold_evidence_covered: bool


def retrieval_scores(
    retrieved_documents: Iterable[DocumentRecord],
    gold_evidence: Iterable[EvidenceId],
) -> RetrievalScores:
    """计算Gold文档召回率和Gold句子证据覆盖率。

    调用方应把某个Top-K搜索结果中的Document传入本函数，因此K由输入结果
    隐式决定。文档召回率按唯一Gold标题计算；证据覆盖率按精确
    ``(title, sent_id)`` 计算。两种输入都会先去重，重复返回同一文档或重复
    标注同一Gold句子都不会抬高分数。

    HotpotQA样本必须至少有一条Supporting Fact；空Gold无法定义有意义的
    Recall/Coverage，因而视为数据错误并抛出异常，而不是返回误导性的分数。
    """
    gold_evidence_set = set(gold_evidence)
    if not gold_evidence_set:
        raise ValueError("gold_evidence must not be empty.")

    # 标题集合回答“相关段落找回了多少”；句子坐标集合回答“证据覆盖了多少”。
    gold_titles = {title for title, _ in gold_evidence_set}
    retrieved_titles: set[str] = set()
    retrieved_evidence: set[EvidenceId] = set()
    seen_doc_ids: set[str] = set()
    for document in retrieved_documents:
        if document["doc_id"] in seen_doc_ids:
            continue
        seen_doc_ids.add(document["doc_id"])
        retrieved_titles.add(document["title"])
        retrieved_evidence.update(
            (document["title"], sentence["sent_id"])
            for sentence in document["sentences"]
        )

    retrieved_gold_titles = gold_titles & retrieved_titles
    covered_gold_evidence = gold_evidence_set & retrieved_evidence
    document_recall = len(retrieved_gold_titles) / len(gold_titles)
    evidence_coverage = len(covered_gold_evidence) / len(gold_evidence_set)
    return RetrievalScores(
        document_recall=document_recall,
        evidence_coverage=evidence_coverage,
        all_gold_documents_retrieved=retrieved_gold_titles == gold_titles,
        all_gold_evidence_covered=covered_gold_evidence == gold_evidence_set,
    )
