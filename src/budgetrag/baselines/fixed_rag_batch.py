"""Fixed RAG的小批量生成、生成后Gold连接和多维指标汇总。"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from statistics import fmean

from budgetrag.baselines.fixed_rag import (
    FixedRAGConfig,
    FixedRAGGenerator,
    FixedRAGResult,
    run_fixed_rag,
)
from budgetrag.evaluation.answer_metrics import answer_f1_score, exact_match_score
from budgetrag.evaluation.evidence_metrics import EvidenceId
from budgetrag.evaluation.retrieval_metrics import retrieval_scores
from budgetrag.retrieval.bm25 import BM25Index
from budgetrag.retrieval.corpus import DocumentRecord


@dataclass(frozen=True, slots=True)
class FixedRAGGenerationInput:
    """一条Fixed RAG生成输入，只包含模型运行前允许看到的信息。"""

    sample_id: str
    question: str
    documents: tuple[DocumentRecord, ...]

    def __post_init__(self) -> None:
        for field_name, value in (
            ("sample_id", self.sample_id),
            ("question", self.question),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string.")
            object.__setattr__(self, field_name, value.strip())
        if not isinstance(self.documents, tuple) or not self.documents:
            raise ValueError("documents must be a non-empty tuple.")
        if any(not isinstance(document, dict) for document in self.documents):
            raise TypeError("every document must be a DocumentRecord dictionary.")

        # 在真正生成前检查ID，避免同一文档重复进入某道题的BM25候选池。
        try:
            doc_ids = [document["doc_id"] for document in self.documents]
        except KeyError as error:
            raise ValueError("every document must contain doc_id.") from error
        if any(not isinstance(doc_id, str) or not doc_id.strip() for doc_id in doc_ids):
            raise ValueError("every document doc_id must be a non-empty string.")
        if len(doc_ids) != len(set(doc_ids)):
            raise ValueError("document doc_ids must be unique within one sample.")


@dataclass(frozen=True, slots=True)
class FixedRAGGold:
    """只在生成完成后使用的一条Gold答案和Supporting Facts。"""

    answer: str
    evidence: tuple[EvidenceId, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.answer, str) or not self.answer.strip():
            raise ValueError("Gold answer must be a non-empty string.")
        object.__setattr__(self, "answer", self.answer.strip())
        if not isinstance(self.evidence, tuple) or not self.evidence:
            raise ValueError("Gold evidence must be a non-empty tuple.")

        for item in self.evidence:
            if not isinstance(item, tuple) or len(item) != 2:
                raise TypeError("every Gold evidence ID must be a (title, sent_id) tuple.")
            title, sent_id = item
            if not isinstance(title, str) or not title.strip():
                raise ValueError("Gold evidence title must be a non-empty string.")
            if isinstance(sent_id, bool) or not isinstance(sent_id, int):
                raise TypeError("Gold evidence sent_id must be an integer.")
            if sent_id < 0:
                raise ValueError("Gold evidence sent_id must not be negative.")
        if len(self.evidence) != len(set(self.evidence)):
            raise ValueError("Gold evidence IDs must be unique within one sample.")


@dataclass(frozen=True, slots=True)
class FixedRAGSampleMetrics:
    """一条Fixed RAG结果的Answer与Retriever诊断指标。"""

    sample_id: str
    exact_match: bool
    f1: float
    precision: float
    recall: float
    document_recall: float
    evidence_coverage: float
    all_gold_documents_retrieved: bool
    all_gold_evidence_covered: bool

    def __post_init__(self) -> None:
        if not isinstance(self.sample_id, str) or not self.sample_id.strip():
            raise ValueError("sample_id must be a non-empty string.")
        object.__setattr__(self, "sample_id", self.sample_id.strip())
        for field_name, value in (
            ("exact_match", self.exact_match),
            ("all_gold_documents_retrieved", self.all_gold_documents_retrieved),
            ("all_gold_evidence_covered", self.all_gold_evidence_covered),
        ):
            if not isinstance(value, bool):
                raise TypeError(f"{field_name} must be a bool.")
        for field_name, value in (
            ("f1", self.f1),
            ("precision", self.precision),
            ("recall", self.recall),
            ("document_recall", self.document_recall),
            ("evidence_coverage", self.evidence_coverage),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{field_name} must be a number.")
            if not isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{field_name} must be finite and between 0 and 1.")

    def to_payload(self) -> dict[str, object]:
        """输出不包含Gold答案或Gold证据内容的逐样本指标。"""
        return {
            "sample_id": self.sample_id,
            "answer": {
                "em": int(self.exact_match),
                "f1": self.f1,
                "precision": self.precision,
                "recall": self.recall,
            },
            "retrieval": {
                "document_recall": self.document_recall,
                "evidence_coverage": self.evidence_coverage,
                "all_gold_documents_retrieved": self.all_gold_documents_retrieved,
                "all_gold_evidence_covered": self.all_gold_evidence_covered,
            },
        }


@dataclass(frozen=True, slots=True)
class FixedRAGBatchEvaluation:
    """同一配置的一批Fixed RAG结果、逐样本指标和派生汇总。"""

    results: tuple[FixedRAGResult, ...]
    sample_metrics: tuple[FixedRAGSampleMetrics, ...]
    config: FixedRAGConfig

    def __post_init__(self) -> None:
        if not isinstance(self.results, tuple) or not self.results:
            raise ValueError("results must be a non-empty tuple.")
        if not isinstance(self.sample_metrics, tuple):
            raise TypeError("sample_metrics must be a tuple.")
        if not isinstance(self.config, FixedRAGConfig):
            raise TypeError("config must be a FixedRAGConfig.")
        if any(not isinstance(result, FixedRAGResult) for result in self.results):
            raise TypeError("every result must be a FixedRAGResult.")
        if any(
            not isinstance(metrics, FixedRAGSampleMetrics)
            for metrics in self.sample_metrics
        ):
            raise TypeError("every metric must be a FixedRAGSampleMetrics.")

        result_ids = tuple(result.sample_id for result in self.results)
        metric_ids = tuple(metrics.sample_id for metrics in self.sample_metrics)
        if len(result_ids) != len(set(result_ids)):
            raise ValueError("Fixed RAG batch sample IDs must be unique.")
        if metric_ids != result_ids:
            raise ValueError("sample metrics must match result order exactly.")
        if any(result.config != self.config for result in self.results):
            raise ValueError("every Fixed RAG result must use the batch config.")

    @property
    def sample_count(self) -> int:
        return len(self.results)

    @property
    def valid_prediction_count(self) -> int:
        return sum(result.is_valid for result in self.results)

    @property
    def error_count(self) -> int:
        return self.sample_count - self.valid_prediction_count

    @property
    def reached_generation_limit_count(self) -> int:
        return sum(result.reached_generation_limit for result in self.results)

    @property
    def mean_answer_em(self) -> float:
        return fmean(metrics.exact_match for metrics in self.sample_metrics)

    @property
    def mean_answer_f1(self) -> float:
        return fmean(metrics.f1 for metrics in self.sample_metrics)

    @property
    def mean_answer_precision(self) -> float:
        return fmean(metrics.precision for metrics in self.sample_metrics)

    @property
    def mean_answer_recall(self) -> float:
        return fmean(metrics.recall for metrics in self.sample_metrics)

    @property
    def mean_document_recall(self) -> float:
        return fmean(metrics.document_recall for metrics in self.sample_metrics)

    @property
    def mean_evidence_coverage(self) -> float:
        return fmean(metrics.evidence_coverage for metrics in self.sample_metrics)

    @property
    def all_gold_documents_rate(self) -> float:
        return fmean(
            metrics.all_gold_documents_retrieved for metrics in self.sample_metrics
        )

    @property
    def all_gold_evidence_rate(self) -> float:
        return fmean(
            metrics.all_gold_evidence_covered for metrics in self.sample_metrics
        )

    @property
    def total_search_calls(self) -> int:
        return sum(result.search_call_count for result in self.results)

    @property
    def mean_search_calls(self) -> float:
        return self.total_search_calls / self.sample_count

    @property
    def total_retrieved_context_tokens(self) -> int:
        return sum(result.retrieved_context_token_count for result in self.results)

    @property
    def total_input_tokens(self) -> int:
        return sum(result.input_token_count for result in self.results)

    @property
    def total_generated_tokens(self) -> int:
        return sum(result.generated_token_count for result in self.results)

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_generated_tokens

    @property
    def mean_retrieved_context_tokens(self) -> float:
        return self.total_retrieved_context_tokens / self.sample_count

    @property
    def mean_input_tokens(self) -> float:
        return self.total_input_tokens / self.sample_count

    @property
    def mean_generated_tokens(self) -> float:
        return self.total_generated_tokens / self.sample_count

    @property
    def mean_total_tokens(self) -> float:
        return self.total_tokens / self.sample_count

    def to_summary_payload(self) -> dict[str, object]:
        """生成不含Gold和原始预测的批次汇总，详细结果另存JSONL。"""
        return {
            "schema_version": 1,
            "method": "fixed_rag",
            "config": self.config.to_payload(),
            "sample_ids": [result.sample_id for result in self.results],
            "statistics": {
                "sample_count": self.sample_count,
                "valid_prediction_count": self.valid_prediction_count,
                "error_count": self.error_count,
                "answer": {
                    "mean_em": self.mean_answer_em,
                    "mean_f1": self.mean_answer_f1,
                    "mean_precision": self.mean_answer_precision,
                    "mean_recall": self.mean_answer_recall,
                },
                "retrieval": {
                    "mean_document_recall": self.mean_document_recall,
                    "mean_evidence_coverage": self.mean_evidence_coverage,
                    "all_gold_documents_rate": self.all_gold_documents_rate,
                    "all_gold_evidence_rate": self.all_gold_evidence_rate,
                },
                "cost": {
                    "total_search_calls": self.total_search_calls,
                    "mean_search_calls": self.mean_search_calls,
                },
                "tokens": {
                    # Context Token已经包含在input中，不能再与input相加。
                    "total_retrieved_context": self.total_retrieved_context_tokens,
                    "total_input": self.total_input_tokens,
                    "total_generated": self.total_generated_tokens,
                    "total": self.total_tokens,
                    "mean_retrieved_context": self.mean_retrieved_context_tokens,
                    "mean_input": self.mean_input_tokens,
                    "mean_generated": self.mean_generated_tokens,
                    "mean_total": self.mean_total_tokens,
                    "reached_generation_limit_count": (
                        self.reached_generation_limit_count
                    ),
                },
            },
        }


def run_fixed_rag_batch(
    inputs: Sequence[FixedRAGGenerationInput],
    generator: FixedRAGGenerator,
    *,
    config: FixedRAGConfig,
) -> tuple[FixedRAGResult, ...]:
    """复用同一个Generator，按固定顺序逐题建立BM25索引并生成答案。"""
    if isinstance(inputs, (str, bytes)) or not isinstance(inputs, Sequence):
        raise TypeError("inputs must be a sequence of FixedRAGGenerationInput.")
    if not inputs:
        raise ValueError("inputs must not be empty.")
    if not isinstance(config, FixedRAGConfig):
        raise TypeError("config must be a FixedRAGConfig.")
    if any(not isinstance(item, FixedRAGGenerationInput) for item in inputs):
        raise TypeError("every input must be a FixedRAGGenerationInput.")
    sample_ids = [item.sample_id for item in inputs]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Fixed RAG batch sample IDs must be unique.")

    results: list[FixedRAGResult] = []
    for item in inputs:
        # HotpotQA Distractor每道题有独立候选池，不能把多道题的Context混成一个索引。
        retriever = BM25Index(item.documents)
        results.append(
            run_fixed_rag(
                item.sample_id,
                item.question,
                retriever,
                generator,
                config=config,
            )
        )
    return tuple(results)


def evaluate_fixed_rag_batch(
    results: Sequence[FixedRAGResult],
    inputs: Sequence[FixedRAGGenerationInput],
    gold_by_id: Mapping[str, FixedRAGGold],
) -> FixedRAGBatchEvaluation:
    """生成完成后接入Gold，计算Answer、Retriever和成本汇总指标。"""
    if isinstance(results, (str, bytes)) or not isinstance(results, Sequence):
        raise TypeError("results must be a sequence of FixedRAGResult.")
    if not results:
        raise ValueError("results must not be empty.")
    if any(not isinstance(result, FixedRAGResult) for result in results):
        raise TypeError("every result must be a FixedRAGResult.")
    if isinstance(inputs, (str, bytes)) or not isinstance(inputs, Sequence):
        raise TypeError("inputs must be a sequence of FixedRAGGenerationInput.")
    if any(not isinstance(item, FixedRAGGenerationInput) for item in inputs):
        raise TypeError("every input must be a FixedRAGGenerationInput.")
    if not isinstance(gold_by_id, Mapping):
        raise TypeError("gold_by_id must be a sample_id-to-FixedRAGGold mapping.")

    result_ids = tuple(result.sample_id for result in results)
    input_ids = tuple(item.sample_id for item in inputs)
    if len(result_ids) != len(set(result_ids)):
        raise ValueError("Fixed RAG batch sample IDs must be unique.")
    if input_ids != result_ids:
        raise ValueError("generation inputs must match result order exactly.")

    gold_ids = set(gold_by_id)
    if gold_ids != set(result_ids):
        missing = sorted(set(result_ids) - gold_ids)
        extra = sorted(gold_ids - set(result_ids))
        raise ValueError(f"Gold sample IDs mismatch; missing={missing}, extra={extra}.")
    if any(not isinstance(gold_by_id[sample_id], FixedRAGGold) for sample_id in result_ids):
        raise TypeError("every Gold value must be a FixedRAGGold.")

    config = results[0].config
    if any(result.config != config for result in results):
        raise ValueError("all Fixed RAG results must use the same config.")

    sample_metrics: list[FixedRAGSampleMetrics] = []
    for result, item in zip(results, inputs, strict=True):
        document_by_id = {document["doc_id"]: document for document in item.documents}
        retrieved_documents: list[DocumentRecord] = []
        for observed in result.observation.documents:
            document = document_by_id.get(observed.doc_id)
            if document is None:
                raise ValueError(
                    f"result {result.sample_id!r} contains a document outside its input."
                )
            # 评估必须使用生成时的同一份语料，防止只匹配ID却误接到已变化的文档。
            observed_sentences = tuple(
                (sentence.sent_id, sentence.evidence_id, sentence.text)
                for sentence in observed.sentences
            )
            input_sentences = tuple(
                (sentence["sent_id"], sentence["evidence_id"], sentence["text"])
                for sentence in document["sentences"]
            )
            if observed.title != document["title"] or observed_sentences != input_sentences:
                raise ValueError(
                    f"result {result.sample_id!r} does not match its generation corpus."
                )
            retrieved_documents.append(document)

        gold = gold_by_id[result.sample_id]
        retrieval = retrieval_scores(retrieved_documents, gold.evidence)
        # 空输出按空预测进入Answer指标，自然得到0分，同时保留其Retriever分数。
        prediction = result.predicted_answer or ""
        f1, precision, recall = answer_f1_score(prediction, gold.answer)
        sample_metrics.append(
            FixedRAGSampleMetrics(
                sample_id=result.sample_id,
                exact_match=exact_match_score(prediction, gold.answer),
                f1=f1,
                precision=precision,
                recall=recall,
                document_recall=retrieval.document_recall,
                evidence_coverage=retrieval.evidence_coverage,
                all_gold_documents_retrieved=(
                    retrieval.all_gold_documents_retrieved
                ),
                all_gold_evidence_covered=retrieval.all_gold_evidence_covered,
            )
        )

    return FixedRAGBatchEvaluation(
        results=tuple(results),
        sample_metrics=tuple(sample_metrics),
        config=config,
    )
