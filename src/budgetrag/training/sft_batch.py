"""把单条启发式构造与质量过滤组合成可审计的批量汇总。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from math import ceil

from budgetrag.evaluation.evidence_metrics import EvidenceId
from budgetrag.retrieval.bm25 import BM25Index
from budgetrag.retrieval.corpus import DocumentRecord
from budgetrag.training.heuristic_builder import (
    HeuristicRejectionReason,
    build_one_search_sufficient_trajectory,
    continue_with_second_search,
)
from budgetrag.training.sft_quality import (
    SFTQualityRejectionReason,
    filter_heuristic_sft_trajectory,
)
from budgetrag.training.sft_schema import CanonicalSFTTrajectory, SFTSource
from budgetrag.training.sft_tokenization import ChatTemplateTokenizer


SFT_V1_TOP_K = 3
SFT_V1_MAX_LENGTH = 4096


@dataclass(frozen=True, slots=True)
class HeuristicSFTBatchInput:
    """一条批量构造输入，显式分开标签和按题候选文档。"""

    source: SFTSource
    question: str
    gold_answer: str
    gold_evidence: tuple[EvidenceId, ...]
    documents: tuple[DocumentRecord, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.source, SFTSource):
            raise TypeError("source must be an SFTSource.")
        for field_name in ("question", "gold_answer"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string.")
            object.__setattr__(self, field_name, value.strip())
        if not isinstance(self.gold_evidence, tuple) or not self.gold_evidence:
            raise ValueError("gold_evidence must be a non-empty tuple.")
        if not isinstance(self.documents, tuple) or not self.documents:
            raise ValueError("documents must be a non-empty tuple.")
        if any(not isinstance(document, dict) for document in self.documents):
            raise TypeError("every document must be a DocumentRecord dictionary.")


class HeuristicSFTOutcomeKind(StrEnum):
    """一条样本在批处理管线中停止的位置。"""

    ACCEPTED = "accepted"
    BUILD_REJECTED = "build_rejected"
    QUALITY_REJECTED = "quality_rejected"


@dataclass(frozen=True, slots=True)
class HeuristicSFTSampleOutcome:
    """保留轻量逐样本结果，不把完整Trajectory复制进汇总。"""

    sample_id: str
    kind: HeuristicSFTOutcomeKind
    search_calls: int
    decision_example_count: int
    completed_token_counts: tuple[int, ...] = ()
    build_rejection_reason: HeuristicRejectionReason | None = None
    quality_rejection_reason: SFTQualityRejectionReason | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.sample_id, str) or not self.sample_id:
            raise ValueError("sample_id must be a non-empty string.")
        if not isinstance(self.kind, HeuristicSFTOutcomeKind):
            raise TypeError("kind must be a HeuristicSFTOutcomeKind.")
        for field_name in ("search_calls", "decision_example_count"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer.")
        if not isinstance(self.completed_token_counts, tuple) or any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in self.completed_token_counts
        ):
            raise ValueError("completed_token_counts must contain positive integers.")
        if len(self.completed_token_counts) > self.decision_example_count:
            raise ValueError("completed Token counts exceed Decision Example count.")

        if self.kind == HeuristicSFTOutcomeKind.ACCEPTED:
            if self.build_rejection_reason is not None or self.quality_rejection_reason is not None:
                raise ValueError("accepted outcome must not contain a rejection reason.")
            if self.decision_example_count == 0:
                raise ValueError("accepted outcome must contain Decision Examples.")
            if len(self.completed_token_counts) != self.decision_example_count:
                raise ValueError("accepted outcome must tokenize every Decision Example.")
        elif self.kind == HeuristicSFTOutcomeKind.BUILD_REJECTED:
            if not isinstance(self.build_rejection_reason, HeuristicRejectionReason):
                raise TypeError("build rejection requires a build rejection reason.")
            if self.quality_rejection_reason is not None:
                raise ValueError("build rejection must not contain a quality reason.")
            if self.decision_example_count != 0 or self.completed_token_counts:
                raise ValueError("build rejection must not contain training examples.")
        else:
            if self.build_rejection_reason is not None:
                raise ValueError("quality rejection must not contain a build reason.")
            if not isinstance(self.quality_rejection_reason, SFTQualityRejectionReason):
                raise TypeError("quality rejection requires a quality rejection reason.")
            if self.decision_example_count == 0:
                raise ValueError("quality rejection requires a completed trajectory.")


@dataclass(frozen=True, slots=True)
class TokenLengthSummary:
    """描述全部已接受Decision Example的Token长度分布。"""

    count: int
    minimum: int
    mean: float
    p50: int
    p90: int
    maximum: int

    def to_payload(self) -> dict[str, int | float]:
        """返回字段顺序稳定、可直接打印或写入JSON的摘要。"""
        return {
            "count": self.count,
            "minimum": self.minimum,
            "mean": self.mean,
            "p50": self.p50,
            "p90": self.p90,
            "maximum": self.maximum,
        }


def _nearest_rank(values: tuple[int, ...], quantile: float) -> int:
    """使用nearest-rank定义返回确定性分位数。"""
    ordered = sorted(values)
    return ordered[max(0, ceil(quantile * len(ordered)) - 1)]


@dataclass(frozen=True, slots=True)
class HeuristicSFTBatchSummary:
    """从轻量逐样本结果派生接受率、拒绝原因和Token统计。"""

    outcomes: tuple[HeuristicSFTSampleOutcome, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.outcomes, tuple) or not self.outcomes:
            raise ValueError("outcomes must be a non-empty tuple.")
        if any(not isinstance(item, HeuristicSFTSampleOutcome) for item in self.outcomes):
            raise TypeError("every outcome must be a HeuristicSFTSampleOutcome.")
        sample_ids = [item.sample_id for item in self.outcomes]
        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError("outcome sample IDs must be unique.")

    def _kind_count(self, kind: HeuristicSFTOutcomeKind) -> int:
        return sum(item.kind == kind for item in self.outcomes)

    @property
    def accepted_token_counts(self) -> tuple[int, ...]:
        """只汇总最终可训练样本，拒绝样本的部分Token不进入分布。"""
        return tuple(
            token_count
            for item in self.outcomes
            if item.kind == HeuristicSFTOutcomeKind.ACCEPTED
            for token_count in item.completed_token_counts
        )

    @property
    def token_length_summary(self) -> TokenLengthSummary | None:
        """没有样本通过时返回None，避免制造无意义的零长度分位数。"""
        values = self.accepted_token_counts
        if not values:
            return None
        return TokenLengthSummary(
            count=len(values),
            minimum=min(values),
            mean=sum(values) / len(values),
            p50=_nearest_rank(values, 0.5),
            p90=_nearest_rank(values, 0.9),
            maximum=max(values),
        )

    @staticmethod
    def _counter_payload(counter: Counter[StrEnum]) -> dict[str, int]:
        return {
            reason.value: counter[reason]
            for reason in sorted(counter, key=lambda item: item.value)
        }

    def to_payload(self) -> dict[str, object]:
        """生成不含完整轨迹和Gold文本的稳定批量摘要。"""
        accepted_count = self._kind_count(HeuristicSFTOutcomeKind.ACCEPTED)
        build_rejected_count = self._kind_count(
            HeuristicSFTOutcomeKind.BUILD_REJECTED
        )
        quality_rejected_count = self._kind_count(
            HeuristicSFTOutcomeKind.QUALITY_REJECTED
        )
        search_calls = Counter(
            item.search_calls
            for item in self.outcomes
            if item.kind == HeuristicSFTOutcomeKind.ACCEPTED
        )
        build_reasons = Counter(
            item.build_rejection_reason
            for item in self.outcomes
            if item.build_rejection_reason is not None
        )
        quality_reasons = Counter(
            item.quality_rejection_reason
            for item in self.outcomes
            if item.quality_rejection_reason is not None
        )
        token_summary = self.token_length_summary
        return {
            "sample_count": len(self.outcomes),
            "accepted_count": accepted_count,
            "build_rejected_count": build_rejected_count,
            "quality_rejected_count": quality_rejected_count,
            "acceptance_rate": accepted_count / len(self.outcomes),
            "accepted_search_call_counts": {
                str(count): search_calls[count] for count in sorted(search_calls)
            },
            "build_rejection_counts": self._counter_payload(build_reasons),
            "quality_rejection_counts": self._counter_payload(quality_reasons),
            "accepted_decision_example_count": len(self.accepted_token_counts),
            "accepted_token_lengths": (
                None if token_summary is None else token_summary.to_payload()
            ),
        }


@dataclass(frozen=True, slots=True)
class HeuristicSFTBatchResult:
    """同时保存可落盘轨迹与同一次构造产生的轻量统计。"""

    trajectories: tuple[CanonicalSFTTrajectory, ...]
    summary: HeuristicSFTBatchSummary

    def __post_init__(self) -> None:
        if not isinstance(self.trajectories, tuple) or any(
            not isinstance(item, CanonicalSFTTrajectory)
            for item in self.trajectories
        ):
            raise TypeError(
                "trajectories must contain CanonicalSFTTrajectory objects."
            )
        if not isinstance(self.summary, HeuristicSFTBatchSummary):
            raise TypeError("summary must be a HeuristicSFTBatchSummary.")

        accepted_sample_ids = tuple(
            item.sample_id
            for item in self.summary.outcomes
            if item.kind == HeuristicSFTOutcomeKind.ACCEPTED
        )
        trajectory_sample_ids = tuple(
            item.source.sample_id for item in self.trajectories
        )
        if trajectory_sample_ids != accepted_sample_ids:
            raise ValueError(
                "trajectory sample IDs must exactly match accepted outcome "
                "sample IDs in batch order."
            )


def build_heuristic_sft_batch(
    samples: Iterable[HeuristicSFTBatchInput],
    *,
    tokenizer: ChatTemplateTokenizer,
    top_k: int = SFT_V1_TOP_K,
    max_length: int = SFT_V1_MAX_LENGTH,
) -> HeuristicSFTBatchResult:
    """单次完成构造与过滤，并返回已接受轨迹及同源统计。"""
    if isinstance(samples, (str, bytes)):
        raise TypeError("samples must contain HeuristicSFTBatchInput items.")
    sample_values = tuple(samples)
    if not sample_values:
        raise ValueError("samples must not be empty.")
    if any(not isinstance(item, HeuristicSFTBatchInput) for item in sample_values):
        raise TypeError("every sample must be a HeuristicSFTBatchInput.")
    sample_ids = [item.source.sample_id for item in sample_values]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("sample IDs must be unique within one batch.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length <= 0:
        raise ValueError("max_length must be a positive integer.")

    trajectories: list[CanonicalSFTTrajectory] = []
    outcomes: list[HeuristicSFTSampleOutcome] = []
    for sample in sample_values:
        index = BM25Index(sample.documents)
        build_result = build_one_search_sufficient_trajectory(
            source=sample.source,
            question=sample.question,
            gold_answer=sample.gold_answer,
            gold_evidence=sample.gold_evidence,
            index=index,
            top_k=top_k,
        )
        if not build_result.is_accepted:
            build_result = continue_with_second_search(
                result=build_result,
                gold_answer=sample.gold_answer,
                gold_evidence=sample.gold_evidence,
                index=index,
            )
        if not build_result.is_accepted:
            assert build_result.rejection_reason is not None
            outcomes.append(
                HeuristicSFTSampleOutcome(
                    sample_id=sample.source.sample_id,
                    kind=HeuristicSFTOutcomeKind.BUILD_REJECTED,
                    search_calls=build_result.trajectory.current_state.search_calls_used,
                    decision_example_count=0,
                    build_rejection_reason=build_result.rejection_reason,
                )
            )
            continue

        canonical = build_result.canonical_trajectory
        assert canonical is not None
        quality = filter_heuristic_sft_trajectory(
            canonical,
            gold_answer=sample.gold_answer,
            gold_evidence=sample.gold_evidence,
            tokenizer=tokenizer,
            max_length=max_length,
        )
        token_counts = tuple(
            item.total_token_count for item in quality.tokenized_examples
        )
        if not quality.is_accepted:
            assert quality.rejection_reason is not None
            outcomes.append(
                HeuristicSFTSampleOutcome(
                    sample_id=sample.source.sample_id,
                    kind=HeuristicSFTOutcomeKind.QUALITY_REJECTED,
                    search_calls=canonical.trajectory.current_state.search_calls_used,
                    decision_example_count=len(canonical.trajectory.steps),
                    completed_token_counts=token_counts,
                    quality_rejection_reason=quality.rejection_reason,
                )
            )
            continue

        trajectories.append(canonical)
        outcomes.append(
            HeuristicSFTSampleOutcome(
                sample_id=sample.source.sample_id,
                kind=HeuristicSFTOutcomeKind.ACCEPTED,
                search_calls=canonical.trajectory.current_state.search_calls_used,
                decision_example_count=len(canonical.trajectory.steps),
                completed_token_counts=token_counts,
            )
        )

    summary = HeuristicSFTBatchSummary(tuple(outcomes))
    return HeuristicSFTBatchResult(tuple(trajectories), summary)


def summarize_heuristic_sft_batch(
    samples: Iterable[HeuristicSFTBatchInput],
    *,
    tokenizer: ChatTemplateTokenizer,
    top_k: int = SFT_V1_TOP_K,
    max_length: int = SFT_V1_MAX_LENGTH,
) -> HeuristicSFTBatchSummary:
    """兼容只需统计的调用方，构造逻辑统一委托给完整批量入口。"""
    return build_heuristic_sft_batch(
        samples,
        tokenizer=tokenizer,
        top_k=top_k,
        max_length=max_length,
    ).summary
