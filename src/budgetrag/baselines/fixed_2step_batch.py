"""Fixed 2-Step RAG 的无 Gold 小批量生成与成本汇总。"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from statistics import fmean

from budgetrag.baselines.fixed_2step import (
    Fixed2Generator,
    Fixed2StepConfig,
    Fixed2StepErrorCode,
    Fixed2StepResult,
    run_fixed_2step,
)
from budgetrag.environment.observation import SearchObservation
from budgetrag.evaluation.answer_metrics import answer_f1_score, exact_match_score
from budgetrag.evaluation.evidence_metrics import EvidenceId
from budgetrag.evaluation.retrieval_metrics import retrieval_scores
from budgetrag.retrieval.bm25 import BM25Index
from budgetrag.retrieval.corpus import DocumentRecord


@dataclass(frozen=True, slots=True)
class Fixed2StepGenerationInput:
    """一条生成输入，只包含运行模型前允许看到的字段。

    Gold Answer 和 Supporting Facts 故意不放在这里。这样批量生成时不可能
    意外把标准答案送进 Retriever 或 Prompt，评估必须在预测落盘后再连接。
    """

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

        # 每道HotpotQA Distractor题都有自己的候选池；重复ID会让去重和成本失真。
        try:
            doc_ids = [document["doc_id"] for document in self.documents]
        except KeyError as error:
            raise ValueError("every document must contain doc_id.") from error
        if any(not isinstance(doc_id, str) or not doc_id.strip() for doc_id in doc_ids):
            raise ValueError("every document doc_id must be a non-empty string.")
        if len(doc_ids) != len(set(doc_ids)):
            raise ValueError("document doc_ids must be unique within one sample.")


@dataclass(frozen=True, slots=True)
class Fixed2StepGold:
    """只在整批生成完成后接入的一条标准答案和Supporting Facts。"""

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
                raise TypeError(
                    "every Gold evidence ID must be a (title, sent_id) tuple."
                )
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
class Fixed2StepSampleMetrics:
    """一条Fixed 2-Step结果的Answer与实际检索覆盖指标。"""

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
        """输出不复制Gold内容的逐样本效果指标。"""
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
class Fixed2StepBatchGeneration:
    """同一配置的一批预测，以及不依赖 Gold 的派生成本和错误统计。"""

    results: tuple[Fixed2StepResult, ...]
    config: Fixed2StepConfig

    def __post_init__(self) -> None:
        if not isinstance(self.results, tuple) or not self.results:
            raise ValueError("results must be a non-empty tuple.")
        if not isinstance(self.config, Fixed2StepConfig):
            raise TypeError("config must be a Fixed2StepConfig.")
        if any(not isinstance(result, Fixed2StepResult) for result in self.results):
            raise TypeError("every result must be a Fixed2StepResult.")

        sample_ids = [result.sample_id for result in self.results]
        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError("Fixed 2-Step batch sample IDs must be unique.")
        if any(result.config != self.config for result in self.results):
            raise ValueError("every Fixed 2-Step result must use the batch config.")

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
    def error_counts(self) -> dict[str, int]:
        """按稳定错误码统计数量，零次出现的类别也保留在结果中。"""
        return {
            error_code.value: sum(
                result.error_code == error_code for result in self.results
            )
            for error_code in Fixed2StepErrorCode
        }


    @property
    def total_search_calls(self) -> int:
        return sum(result.search_call_count for result in self.results)

    @property
    def mean_search_calls(self) -> float:
        return self.total_search_calls / self.sample_count

    @property
    def completed_second_search_count(self) -> int:
        """统计真正执行了第二次 Retriever 调用的样本数。"""
        return sum(result.second_observation is not None for result in self.results)

    @property
    def duplicate_query_count(self) -> int:
        return sum(result.is_duplicate_query is True for result in self.results)

    @property
    def total_retrieved_documents(self) -> int:
        return sum(result.retrieved_document_count for result in self.results)

    @property
    def total_unique_documents(self) -> int:
        return sum(result.unique_document_count for result in self.results)

    @property
    def total_duplicate_documents(self) -> int:
        return sum(result.duplicate_document_count for result in self.results)

    @property
    def total_first_context_tokens(self) -> int:
        return sum(result.first_context_token_count for result in self.results)

    @property
    def total_final_context_tokens(self) -> int:
        return sum(result.final_context_token_count for result in self.results)

    @property
    def total_retrieved_context_tokens(self) -> int:
        return sum(result.retrieved_context_token_count for result in self.results)

    @property
    def total_query_input_tokens(self) -> int:
        return sum(result.query_input_token_count for result in self.results)

    @property
    def total_query_generated_tokens(self) -> int:
        return sum(result.query_generated_token_count for result in self.results)

    @property
    def total_answer_input_tokens(self) -> int:
        return sum(result.answer_input_token_count for result in self.results)

    @property
    def total_answer_generated_tokens(self) -> int:
        return sum(result.answer_generated_token_count for result in self.results)

    @property
    def total_input_tokens(self) -> int:
        return sum(result.input_token_count for result in self.results)

    @property
    def total_generated_tokens(self) -> int:
        return sum(result.generated_token_count for result in self.results)

    @property
    def total_tokens(self) -> int:
        return sum(result.total_token_count for result in self.results)

    @property
    def mean_total_tokens(self) -> float:
        return self.total_tokens / self.sample_count

    def to_summary_payload(self) -> dict[str, object]:
        """生成不含 Gold 和原始模型文本的批次汇总。"""
        return {
            "schema_version": 1,
            "method": "fixed_2step_rag",
            "config": self.config.to_payload(),
            "sample_ids": [result.sample_id for result in self.results],
            "statistics": {
                "sample_count": self.sample_count,
                "valid_prediction_count": self.valid_prediction_count,
                "error_count": self.error_count,
                "errors": self.error_counts,
                "cost": {
                    "total_search_calls": self.total_search_calls,
                    "mean_search_calls": self.mean_search_calls,
                    "completed_second_search_count": (
                        self.completed_second_search_count
                    ),
                    "duplicate_query_count": self.duplicate_query_count,
                    "retrieved_documents": self.total_retrieved_documents,
                    "unique_documents": self.total_unique_documents,
                    "duplicate_documents": self.total_duplicate_documents,
                },
                "tokens": {
                    # Context Token已经包含在完整input中，不能再相加到total里。
                    "retrieved_context": {
                        "first": self.total_first_context_tokens,
                        "final": self.total_final_context_tokens,
                        "total": self.total_retrieved_context_tokens,
                    },
                    "query_generation": {
                        "input": self.total_query_input_tokens,
                        "generated": self.total_query_generated_tokens,
                        "total": (
                            self.total_query_input_tokens
                            + self.total_query_generated_tokens
                        ),
                    },
                    "answer_generation": {
                        "input": self.total_answer_input_tokens,
                        "generated": self.total_answer_generated_tokens,
                        "total": (
                            self.total_answer_input_tokens
                            + self.total_answer_generated_tokens
                        ),
                    },
                    "input": self.total_input_tokens,
                    "generated": self.total_generated_tokens,
                    "total": self.total_tokens,
                    "mean_total": self.mean_total_tokens,
                },
            },
        }


@dataclass(frozen=True, slots=True)
class Fixed2StepBatchEvaluation:
    """无Gold批量结果与生成后效果指标形成的可信评价对象。"""

    generation: Fixed2StepBatchGeneration
    sample_metrics: tuple[Fixed2StepSampleMetrics, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.generation, Fixed2StepBatchGeneration):
            raise TypeError("generation must be a Fixed2StepBatchGeneration.")
        if not isinstance(self.sample_metrics, tuple):
            raise TypeError("sample_metrics must be a tuple.")
        if any(
            not isinstance(metrics, Fixed2StepSampleMetrics)
            for metrics in self.sample_metrics
        ):
            raise TypeError("every metric must be a Fixed2StepSampleMetrics.")

        result_ids = tuple(
            result.sample_id for result in self.generation.results
        )
        metric_ids = tuple(metrics.sample_id for metrics in self.sample_metrics)
        if metric_ids != result_ids:
            raise ValueError("sample metrics must match result order exactly.")

    @property
    def sample_count(self) -> int:
        return self.generation.sample_count

    @property
    def valid_prediction_count(self) -> int:
        return self.generation.valid_prediction_count

    @property
    def error_count(self) -> int:
        return self.generation.error_count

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

    def to_summary_payload(self) -> dict[str, object]:
        """在预测侧汇总上增加效果指标，仍不保存Gold或原始预测。"""
        payload = self.generation.to_summary_payload()
        statistics = payload["statistics"]
        if not isinstance(statistics, dict):
            raise TypeError("generation summary statistics must be a dictionary.")
        statistics["answer"] = {
            "mean_em": self.mean_answer_em,
            "mean_f1": self.mean_answer_f1,
            "mean_precision": self.mean_answer_precision,
            "mean_recall": self.mean_answer_recall,
        }
        statistics["retrieval"] = {
            "mean_document_recall": self.mean_document_recall,
            "mean_evidence_coverage": self.mean_evidence_coverage,
            "all_gold_documents_rate": self.all_gold_documents_rate,
            "all_gold_evidence_rate": self.all_gold_evidence_rate,
        }
        return payload


def run_fixed_2step_batch(
    inputs: Sequence[Fixed2StepGenerationInput],
    generator: Fixed2Generator,
    *,
    config: Fixed2StepConfig,
) -> Fixed2StepBatchGeneration:
    """按输入顺序运行一批样本，每道题使用独立BM25候选池。"""
    if isinstance(inputs, (str, bytes)) or not isinstance(inputs, Sequence):
        raise TypeError("inputs must be a sequence of Fixed2StepGenerationInput.")
    if not inputs:
        raise ValueError("inputs must not be empty.")
    if not isinstance(config, Fixed2StepConfig):
        raise TypeError("config must be a Fixed2StepConfig.")
    if any(not isinstance(item, Fixed2StepGenerationInput) for item in inputs):
        raise TypeError("every input must be a Fixed2StepGenerationInput.")

    sample_ids = [item.sample_id for item in inputs]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Fixed 2-Step batch sample IDs must be unique.")

    results: list[Fixed2StepResult] = []
    for item in inputs:
        # Distractor模式不能把不同问题的Context混成一个全局小索引。
        retriever = BM25Index(item.documents)
        results.append(
            run_fixed_2step(
                item.sample_id,
                item.question,
                retriever,
                generator,
                config=config,
            )
        )
    return Fixed2StepBatchGeneration(tuple(results), config)


def _documents_from_observation(
    observation: SearchObservation,
    document_by_id: Mapping[str, DocumentRecord],
    *,
    sample_id: str,
) -> list[DocumentRecord]:
    """把Observation安全映射回生成语料，拒绝外来或内容变化的文档。"""
    retrieved_documents: list[DocumentRecord] = []
    for observed in observation.documents:
        document = document_by_id.get(observed.doc_id)
        if document is None:
            raise ValueError(
                f"result {sample_id!r} contains a document outside its input."
            )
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
                f"result {sample_id!r} does not match its generation corpus."
            )
        retrieved_documents.append(document)
    return retrieved_documents


def evaluate_fixed_2step_batch(
    generation: Fixed2StepBatchGeneration,
    inputs: Sequence[Fixed2StepGenerationInput],
    gold_by_id: Mapping[str, Fixed2StepGold],
) -> Fixed2StepBatchEvaluation:
    """在整批生成结束后严格连接Gold并计算Answer/Retrieval指标。"""
    if not isinstance(generation, Fixed2StepBatchGeneration):
        raise TypeError("generation must be a Fixed2StepBatchGeneration.")
    if isinstance(inputs, (str, bytes)) or not isinstance(inputs, Sequence):
        raise TypeError("inputs must be a sequence of Fixed2StepGenerationInput.")
    if any(not isinstance(item, Fixed2StepGenerationInput) for item in inputs):
        raise TypeError("every input must be a Fixed2StepGenerationInput.")
    if not isinstance(gold_by_id, Mapping):
        raise TypeError("gold_by_id must be a sample_id-to-Fixed2StepGold mapping.")

    result_ids = tuple(result.sample_id for result in generation.results)
    input_ids = tuple(item.sample_id for item in inputs)
    if input_ids != result_ids:
        raise ValueError("generation inputs must match result order exactly.")

    gold_ids = set(gold_by_id)
    if gold_ids != set(result_ids):
        missing = sorted(set(result_ids) - gold_ids)
        extra = sorted(gold_ids - set(result_ids))
        raise ValueError(f"Gold sample IDs mismatch; missing={missing}, extra={extra}.")
    if any(
        not isinstance(gold_by_id[sample_id], Fixed2StepGold)
        for sample_id in result_ids
    ):
        raise TypeError("every Gold value must be a Fixed2StepGold.")

    sample_metrics: list[Fixed2StepSampleMetrics] = []
    for result, item in zip(generation.results, inputs, strict=True):
        if result.question != item.question:
            raise ValueError(
                f"result {result.sample_id!r} question does not match its input."
            )
        document_by_id = {
            document["doc_id"]: document for document in item.documents
        }
        # Query阶段失败只有first Observation；成功或空答案则评价两次检索并集。
        retrieved_documents = _documents_from_observation(
            result.first_observation,
            document_by_id,
            sample_id=result.sample_id,
        )
        if result.second_observation is not None:
            retrieved_documents.extend(
                _documents_from_observation(
                    result.second_observation,
                    document_by_id,
                    sample_id=result.sample_id,
                )
            )

        gold = gold_by_id[result.sample_id]
        retrieval = retrieval_scores(retrieved_documents, gold.evidence)
        # 所有错误样本都留在分母中；无有效答案时自然按空预测得到0分。
        prediction = result.predicted_answer or ""
        f1, precision, recall = answer_f1_score(prediction, gold.answer)
        sample_metrics.append(
            Fixed2StepSampleMetrics(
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

    return Fixed2StepBatchEvaluation(
        generation=generation,
        sample_metrics=tuple(sample_metrics),
    )
