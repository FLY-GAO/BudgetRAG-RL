"""ReAct的无Gold批量生成，以及生成后严格Gold连接评价。"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from statistics import fmean

from budgetrag.agents.runner import AgentGenerator
from budgetrag.baselines.react import (
    ReActConfig,
    ReActResult,
    run_react,
)
from budgetrag.environment.observation import SearchObservation
from budgetrag.evaluation.answer_metrics import answer_f1_score, exact_match_score
from budgetrag.evaluation.evidence_metrics import EvidenceId, evidence_scores
from budgetrag.evaluation.retrieval_metrics import retrieval_scores
from budgetrag.retrieval.corpus import DocumentRecord


@dataclass(frozen=True, slots=True)
class ReActGenerationInput:
    """一条模型运行输入，故意不包含Gold Answer或Supporting Facts。"""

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

        # 每题都有自己的Distractor候选池；重复ID会破坏检索和去重统计。
        try:
            document_ids = [document["doc_id"] for document in self.documents]
        except KeyError as error:
            raise ValueError("every document must contain doc_id.") from error
        if any(
            not isinstance(document_id, str) or not document_id.strip()
            for document_id in document_ids
        ):
            raise ValueError("every document doc_id must be a non-empty string.")
        if len(document_ids) != len(set(document_ids)):
            raise ValueError("document doc_ids must be unique within one sample.")


@dataclass(frozen=True, slots=True)
class ReActGold:
    """只允许在整批生成完成后接入的答案和Supporting Facts。"""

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
class ReActSampleMetrics:
    """分别保存答案、检索覆盖和最终引用证据指标。"""

    sample_id: str
    exact_match: bool
    answer_f1: float
    answer_precision: float
    answer_recall: float
    document_recall: float
    retrieval_evidence_coverage: float
    all_gold_documents_retrieved: bool
    all_gold_evidence_retrieved: bool
    evidence_em: float
    evidence_precision: float
    evidence_recall: float
    evidence_f1: float

    def __post_init__(self) -> None:
        if not isinstance(self.sample_id, str) or not self.sample_id.strip():
            raise ValueError("sample_id must be a non-empty string.")
        object.__setattr__(self, "sample_id", self.sample_id.strip())
        for field_name, value in (
            ("exact_match", self.exact_match),
            ("all_gold_documents_retrieved", self.all_gold_documents_retrieved),
            ("all_gold_evidence_retrieved", self.all_gold_evidence_retrieved),
        ):
            if not isinstance(value, bool):
                raise TypeError(f"{field_name} must be a bool.")
        for field_name, value in (
            ("answer_f1", self.answer_f1),
            ("answer_precision", self.answer_precision),
            ("answer_recall", self.answer_recall),
            ("document_recall", self.document_recall),
            ("retrieval_evidence_coverage", self.retrieval_evidence_coverage),
            ("evidence_em", self.evidence_em),
            ("evidence_precision", self.evidence_precision),
            ("evidence_recall", self.evidence_recall),
            ("evidence_f1", self.evidence_f1),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{field_name} must be a number.")
            if not isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"{field_name} must be finite and between 0 and 1."
                )

    def to_payload(self) -> dict[str, object]:
        """输出指标值而不复制Gold答案或Supporting Facts。"""
        return {
            "sample_id": self.sample_id,
            "answer": {
                "em": int(self.exact_match),
                "f1": self.answer_f1,
                "precision": self.answer_precision,
                "recall": self.answer_recall,
            },
            "retrieval": {
                "document_recall": self.document_recall,
                "evidence_coverage": self.retrieval_evidence_coverage,
                "all_gold_documents_retrieved": (
                    self.all_gold_documents_retrieved
                ),
                "all_gold_evidence_retrieved": self.all_gold_evidence_retrieved,
            },
            "evidence": {
                "em": self.evidence_em,
                "precision": self.evidence_precision,
                "recall": self.evidence_recall,
                "f1": self.evidence_f1,
            },
        }


@dataclass(frozen=True, slots=True)
class ReActBatchGeneration:
    """同一配置的一批动态轨迹，以及不依赖Gold的派生统计。"""

    results: tuple[ReActResult, ...]
    config: ReActConfig

    def __post_init__(self) -> None:
        if not isinstance(self.results, tuple) or not self.results:
            raise ValueError("results must be a non-empty tuple.")
        if not isinstance(self.config, ReActConfig):
            raise TypeError("config must be a ReActConfig.")
        if any(not isinstance(result, ReActResult) for result in self.results):
            raise TypeError("every result must be a ReActResult.")

        sample_ids = [result.sample_id for result in self.results]
        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError("ReAct batch sample IDs must be unique.")
        if any(result.config != self.config for result in self.results):
            raise ValueError("every ReAct result must use the batch config.")

    @property
    def sample_count(self) -> int:
        return len(self.results)

    @property
    def valid_prediction_count(self) -> int:
        return sum(result.is_valid_prediction for result in self.results)

    @property
    def error_count(self) -> int:
        return self.sample_count - self.valid_prediction_count

    @property
    def error_counts(self) -> dict[str, int]:
        """只统计真实出现的稳定失败码，并排序保证序列化结果确定。"""
        counts: dict[str, int] = {}
        for result in self.results:
            if result.failure_code is not None:
                counts[result.failure_code] = counts.get(result.failure_code, 0) + 1
        return dict(sorted(counts.items()))

    @property
    def total_actions(self) -> int:
        return sum(result.action_count for result in self.results)

    @property
    def mean_actions(self) -> float:
        return self.total_actions / self.sample_count

    @property
    def total_search_calls(self) -> int:
        return sum(result.search_call_count for result in self.results)

    @property
    def mean_search_calls(self) -> float:
        return self.total_search_calls / self.sample_count

    @property
    def total_duplicate_queries(self) -> int:
        return sum(result.duplicate_query_count for result in self.results)

    @property
    def total_retrieved_documents(self) -> int:
        return sum(result.retrieved_document_count for result in self.results)

    @property
    def total_unique_documents(self) -> int:
        """按样本内去重后求和，不把不同问题的相同文档错误合并。"""
        return sum(result.unique_document_count for result in self.results)

    @property
    def total_duplicate_documents(self) -> int:
        return sum(result.duplicate_document_count for result in self.results)

    @property
    def total_input_tokens(self) -> int:
        return sum(result.total_input_tokens for result in self.results)

    @property
    def total_generated_tokens(self) -> int:
        return sum(result.total_generated_tokens for result in self.results)

    @property
    def total_tokens(self) -> int:
        return sum(result.total_tokens for result in self.results)

    @property
    def mean_total_tokens(self) -> float:
        return self.total_tokens / self.sample_count

    def to_summary_payload(self) -> dict[str, object]:
        """输出不含Gold、问题、Action原文和预测答案的批次汇总。"""
        return {
            "schema_version": 1,
            "method": "react_agent",
            "config": self.config.to_payload(),
            "sample_ids": [result.sample_id for result in self.results],
            "statistics": {
                "sample_count": self.sample_count,
                "valid_prediction_count": self.valid_prediction_count,
                "error_count": self.error_count,
                "errors": self.error_counts,
                "behavior": {
                    "total_actions": self.total_actions,
                    "mean_actions": self.mean_actions,
                    "total_search_calls": self.total_search_calls,
                    "mean_search_calls": self.mean_search_calls,
                    "duplicate_queries": self.total_duplicate_queries,
                    "retrieved_documents": self.total_retrieved_documents,
                    "unique_documents": self.total_unique_documents,
                    "duplicate_documents": self.total_duplicate_documents,
                },
                "tokens": {
                    "input": self.total_input_tokens,
                    "generated": self.total_generated_tokens,
                    "total": self.total_tokens,
                    "mean_total": self.mean_total_tokens,
                },
            },
        }


@dataclass(frozen=True, slots=True)
class ReActBatchEvaluation:
    """无Gold生成结果与后接入指标组成的完整批量评价。"""

    generation: ReActBatchGeneration
    sample_metrics: tuple[ReActSampleMetrics, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.generation, ReActBatchGeneration):
            raise TypeError("generation must be a ReActBatchGeneration.")
        if not isinstance(self.sample_metrics, tuple):
            raise TypeError("sample_metrics must be a tuple.")
        if any(
            not isinstance(metrics, ReActSampleMetrics)
            for metrics in self.sample_metrics
        ):
            raise TypeError("every metric must be a ReActSampleMetrics.")

        result_ids = tuple(
            result.sample_id for result in self.generation.results
        )
        metric_ids = tuple(metrics.sample_id for metrics in self.sample_metrics)
        if metric_ids != result_ids:
            raise ValueError("sample metrics must match result order exactly.")

    @property
    def mean_answer_em(self) -> float:
        return fmean(metrics.exact_match for metrics in self.sample_metrics)

    @property
    def mean_answer_f1(self) -> float:
        return fmean(metrics.answer_f1 for metrics in self.sample_metrics)

    @property
    def mean_answer_precision(self) -> float:
        return fmean(
            metrics.answer_precision for metrics in self.sample_metrics
        )

    @property
    def mean_answer_recall(self) -> float:
        return fmean(metrics.answer_recall for metrics in self.sample_metrics)

    @property
    def mean_document_recall(self) -> float:
        return fmean(metrics.document_recall for metrics in self.sample_metrics)

    @property
    def mean_retrieval_evidence_coverage(self) -> float:
        return fmean(
            metrics.retrieval_evidence_coverage
            for metrics in self.sample_metrics
        )

    @property
    def all_gold_documents_rate(self) -> float:
        return fmean(
            metrics.all_gold_documents_retrieved
            for metrics in self.sample_metrics
        )

    @property
    def all_gold_evidence_retrieved_rate(self) -> float:
        return fmean(
            metrics.all_gold_evidence_retrieved
            for metrics in self.sample_metrics
        )

    @property
    def mean_evidence_em(self) -> float:
        return fmean(metrics.evidence_em for metrics in self.sample_metrics)

    @property
    def mean_evidence_precision(self) -> float:
        return fmean(
            metrics.evidence_precision for metrics in self.sample_metrics
        )

    @property
    def mean_evidence_recall(self) -> float:
        return fmean(metrics.evidence_recall for metrics in self.sample_metrics)

    @property
    def mean_evidence_f1(self) -> float:
        return fmean(metrics.evidence_f1 for metrics in self.sample_metrics)

    def to_summary_payload(self) -> dict[str, object]:
        """在预测侧成本汇总上增加质量均值，仍不保存Gold内容。"""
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
            "mean_evidence_coverage": self.mean_retrieval_evidence_coverage,
            "all_gold_documents_rate": self.all_gold_documents_rate,
            "all_gold_evidence_rate": self.all_gold_evidence_retrieved_rate,
        }
        statistics["evidence"] = {
            "mean_em": self.mean_evidence_em,
            "mean_precision": self.mean_evidence_precision,
            "mean_recall": self.mean_evidence_recall,
            "mean_f1": self.mean_evidence_f1,
        }
        return payload


def run_react_batch(
    inputs: Sequence[ReActGenerationInput],
    generator: AgentGenerator,
    *,
    config: ReActConfig,
) -> ReActBatchGeneration:
    """复用同一个Generator，按固定顺序在独立候选池上运行ReAct。"""
    if isinstance(inputs, (str, bytes)) or not isinstance(inputs, Sequence):
        raise TypeError("inputs must be a sequence of ReActGenerationInput.")
    if not inputs:
        raise ValueError("inputs must not be empty.")
    if not isinstance(config, ReActConfig):
        raise TypeError("config must be a ReActConfig.")
    if any(not isinstance(item, ReActGenerationInput) for item in inputs):
        raise TypeError("every input must be a ReActGenerationInput.")

    sample_ids = [item.sample_id for item in inputs]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("ReAct batch sample IDs must be unique.")

    results: list[ReActResult] = []
    for item in inputs:
        # run_react会为每道题新建BM25、Episode和Trajectory，防止跨题状态泄漏。
        results.append(
            run_react(
                item.sample_id,
                item.question,
                item.documents,
                generator,
                config=config,
            )
        )
    return ReActBatchGeneration(tuple(results), config)


def _documents_from_observation(
    observation: SearchObservation,
    document_by_id: Mapping[str, DocumentRecord],
    *,
    sample_id: str,
) -> list[DocumentRecord]:
    """把检索结果安全映射回生成语料，拒绝外来或已变化的文档。"""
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
        if (
            observed.title != document["title"]
            or observed_sentences != input_sentences
        ):
            raise ValueError(
                f"result {sample_id!r} does not match its generation corpus."
            )
        retrieved_documents.append(document)
    return retrieved_documents


def _evidence_coordinates_by_id(
    documents: Sequence[DocumentRecord],
) -> dict[str, EvidenceId]:
    """把Agent使用的稳定Evidence ID映射到HotpotQA评测坐标。"""
    coordinates: dict[str, EvidenceId] = {}
    for document in documents:
        for sentence in document["sentences"]:
            evidence_id = sentence["evidence_id"]
            coordinate = (document["title"], sentence["sent_id"])
            previous = coordinates.get(evidence_id)
            if previous is not None and previous != coordinate:
                raise ValueError(
                    f"evidence_id {evidence_id!r} maps to multiple coordinates."
                )
            coordinates[evidence_id] = coordinate
    return coordinates


def evaluate_react_batch(
    generation: ReActBatchGeneration,
    inputs: Sequence[ReActGenerationInput],
    gold_by_id: Mapping[str, ReActGold],
) -> ReActBatchEvaluation:
    """在整批Agent运行完成后连接Gold并分别评价三层质量。"""
    if not isinstance(generation, ReActBatchGeneration):
        raise TypeError("generation must be a ReActBatchGeneration.")
    if isinstance(inputs, (str, bytes)) or not isinstance(inputs, Sequence):
        raise TypeError("inputs must be a sequence of ReActGenerationInput.")
    if any(not isinstance(item, ReActGenerationInput) for item in inputs):
        raise TypeError("every input must be a ReActGenerationInput.")
    if not isinstance(gold_by_id, Mapping):
        raise TypeError("gold_by_id must be a sample_id-to-ReActGold mapping.")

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
        not isinstance(gold_by_id[sample_id], ReActGold)
        for sample_id in result_ids
    ):
        raise TypeError("every Gold value must be a ReActGold.")

    sample_metrics: list[ReActSampleMetrics] = []
    for result, item in zip(generation.results, inputs, strict=True):
        if result.question != item.question:
            raise ValueError(
                f"result {result.sample_id!r} question does not match its input."
            )

        document_by_id = {
            document["doc_id"]: document for document in item.documents
        }
        retrieved_documents: list[DocumentRecord] = []
        for step in result.loop.trajectory.steps:
            if step.observation is not None:
                retrieved_documents.extend(
                    _documents_from_observation(
                        step.observation,
                        document_by_id,
                        sample_id=result.sample_id,
                    )
                )

        coordinate_by_evidence_id = _evidence_coordinates_by_id(item.documents)
        gold = gold_by_id[result.sample_id]
        input_coordinates = set(coordinate_by_evidence_id.values())
        missing_gold_evidence = sorted(set(gold.evidence) - input_coordinates)
        if missing_gold_evidence:
            raise ValueError(
                f"Gold evidence for {result.sample_id!r} is outside its input: "
                f"{missing_gold_evidence}."
            )

        cited_coordinates: list[EvidenceId] = []
        for evidence_id in result.cited_evidence:
            coordinate = coordinate_by_evidence_id.get(evidence_id)
            if coordinate is None:
                raise ValueError(
                    f"result {result.sample_id!r} cites evidence outside its input."
                )
            cited_coordinates.append(coordinate)

        retrieval = retrieval_scores(retrieved_documents, gold.evidence)
        citation = evidence_scores(cited_coordinates, gold.evidence)
        # Invalid Action等失败结果仍进入分母，空预测会自然得到Answer 0分。
        prediction = result.predicted_answer or ""
        answer_f1, answer_precision, answer_recall = answer_f1_score(
            prediction,
            gold.answer,
        )
        sample_metrics.append(
            ReActSampleMetrics(
                sample_id=result.sample_id,
                exact_match=exact_match_score(prediction, gold.answer),
                answer_f1=answer_f1,
                answer_precision=answer_precision,
                answer_recall=answer_recall,
                document_recall=retrieval.document_recall,
                retrieval_evidence_coverage=retrieval.evidence_coverage,
                all_gold_documents_retrieved=(
                    retrieval.all_gold_documents_retrieved
                ),
                all_gold_evidence_retrieved=(
                    retrieval.all_gold_evidence_covered
                ),
                evidence_em=citation.em,
                evidence_precision=citation.precision,
                evidence_recall=citation.recall,
                evidence_f1=citation.f1,
            )
        )

    return ReActBatchEvaluation(
        generation=generation,
        sample_metrics=tuple(sample_metrics),
    )
