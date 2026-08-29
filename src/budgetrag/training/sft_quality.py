"""Canonical启发式SFT轨迹入库前的统一质量过滤。"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from budgetrag.environment.actions import SearchAction
from budgetrag.evaluation.answer_metrics import answer_f1_score, exact_match_score
from budgetrag.evaluation.evidence_metrics import EvidenceId, evidence_scores
from budgetrag.training.heuristic_builder import HEURISTIC_BUILDER_NAME
from budgetrag.training.sft_examples import expand_sft_decision_examples
from budgetrag.training.sft_schema import CanonicalSFTTrajectory
from budgetrag.training.sft_tokenization import (
    ChatTemplateTokenizer,
    SFTSequenceTooLongError,
    TokenizedSFTExample,
    tokenize_sft_decision_example,
)


class SFTQualityRejectionReason(StrEnum):
    """轨迹结构合法后仍可能触发的入库拒绝原因。"""

    ANSWER_MISMATCH = "answer_mismatch"
    EVIDENCE_MISMATCH = "evidence_mismatch"
    FIRST_QUERY_NOT_ORIGINAL = "first_query_not_original"
    UNGROUNDED_SEARCH_QUERY = "ungrounded_search_query"
    DUPLICATE_SEARCH_QUERY = "duplicate_search_query"
    EXAMPLE_TOO_LONG = "example_too_long"


class QueryGroundingKind(StrEnum):
    """质量过滤重新确认的Search Query可见来源。"""

    ORIGINAL_QUESTION = "original_question"
    QUESTION = "question"
    OBSERVATION_TITLE = "observation_title"
    OBSERVATION_SENTENCE = "observation_sentence"


@dataclass(frozen=True, slots=True)
class SearchQueryGrounding:
    """记录一个已执行Search Query在此前可见状态中的来源。"""

    search_step: int
    query: str
    source_kind: QueryGroundingKind
    source_step: int
    document_title: str | None = None
    evidence_id: str | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.search_step, bool)
            or not isinstance(self.search_step, int)
            or self.search_step <= 0
        ):
            raise ValueError("search_step must be a positive integer.")
        if not isinstance(self.query, str) or not self.query:
            raise ValueError("query must be a non-empty string.")
        if not isinstance(self.source_kind, QueryGroundingKind):
            raise TypeError("source_kind must be a QueryGroundingKind.")
        if (
            isinstance(self.source_step, bool)
            or not isinstance(self.source_step, int)
            or not 0 <= self.source_step < self.search_step
        ):
            raise ValueError("source_step must precede search_step.")
        if self.source_kind in {
            QueryGroundingKind.ORIGINAL_QUESTION,
            QueryGroundingKind.QUESTION,
        }:
            if self.source_step != 0:
                raise ValueError("Question grounding must use source_step=0.")
            if self.document_title is not None or self.evidence_id is not None:
                raise ValueError("Question grounding must not contain document fields.")
        elif not isinstance(self.document_title, str) or not self.document_title:
            raise ValueError("Observation grounding requires a document title.")
        elif self.source_kind == QueryGroundingKind.OBSERVATION_SENTENCE:
            if not isinstance(self.evidence_id, str) or not self.evidence_id:
                raise ValueError("Sentence grounding requires an evidence ID.")
        elif self.evidence_id is not None:
            raise ValueError("Title grounding must not contain an evidence ID.")


@dataclass(frozen=True, slots=True)
class SFTQualityResult:
    """保存入库质量指标、Query来源、Token结果和可统计拒绝原因。"""

    canonical_trajectory: CanonicalSFTTrajectory
    rejection_reason: SFTQualityRejectionReason | None
    detail: str | None
    answer_em: float
    answer_f1: float
    evidence_em: float
    evidence_f1: float
    query_groundings: tuple[SearchQueryGrounding, ...] = ()
    tokenized_examples: tuple[TokenizedSFTExample, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.canonical_trajectory, CanonicalSFTTrajectory):
            raise TypeError("canonical_trajectory must be a CanonicalSFTTrajectory.")
        if (self.rejection_reason is None) != (self.detail is None):
            raise ValueError("rejection_reason and detail must appear together.")
        for field_name in ("answer_em", "answer_f1", "evidence_em", "evidence_f1"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{field_name} must be a number.")
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{field_name} must be between zero and one.")
        if not isinstance(self.query_groundings, tuple) or any(
            not isinstance(item, SearchQueryGrounding)
            for item in self.query_groundings
        ):
            raise TypeError("query_groundings must contain SearchQueryGrounding items.")
        if not isinstance(self.tokenized_examples, tuple) or any(
            not isinstance(item, TokenizedSFTExample)
            for item in self.tokenized_examples
        ):
            raise TypeError("tokenized_examples must contain TokenizedSFTExample items.")
        if self.rejection_reason is None and not self.tokenized_examples:
            raise ValueError("accepted quality result must contain tokenized examples.")

    @property
    def is_accepted(self) -> bool:
        """表示轨迹是否通过全部入库检查。"""
        return self.rejection_reason is None


def _normalize_gold_evidence(
    gold_evidence: Iterable[EvidenceId],
) -> tuple[EvidenceId, ...]:
    """把Gold Supporting Facts严格收窄为非空稳定集合。"""
    if isinstance(gold_evidence, (str, bytes)):
        raise TypeError("gold_evidence must contain (title, sent_id) tuples.")
    values = list(gold_evidence)
    for value in values:
        if not isinstance(value, tuple) or len(value) != 2:
            raise TypeError("every Gold evidence item must be a tuple of length two.")
        title, sent_id = value
        if not isinstance(title, str) or not title:
            raise ValueError("every Gold title must be non-empty.")
        if isinstance(sent_id, bool) or not isinstance(sent_id, int) or sent_id < 0:
            raise ValueError("every Gold sent_id must be a non-negative integer.")
    if not values:
        raise ValueError("gold_evidence must not be empty.")
    return tuple(sorted(set(values)))


def _evidence_id_to_coordinate(
    canonical: CanonicalSFTTrajectory,
) -> dict[str, EvidenceId]:
    """从全部Observation重建稳定Evidence ID到官方坐标的映射。"""
    lookup: dict[str, EvidenceId] = {}
    for step in canonical.trajectory.steps:
        if step.observation is None:
            continue
        for document in step.observation.documents:
            for sentence in document.sentences:
                coordinate = (document.title, sentence.sent_id)
                existing = lookup.get(sentence.evidence_id)
                if existing is not None and existing != coordinate:
                    raise ValueError(
                        f"evidence ID maps to conflicting coordinates: "
                        f"{sentence.evidence_id}"
                    )
                lookup[sentence.evidence_id] = coordinate
    return lookup


def _find_later_query_grounding(
    canonical: CanonicalSFTTrajectory,
    *,
    step_offset: int,
    query: str,
) -> SearchQueryGrounding | None:
    """在Question及当前Search之前的Observation中定位完整Query。"""
    trajectory = canonical.trajectory
    search_step = step_offset + 1
    if query in trajectory.initial_state.question:
        return SearchQueryGrounding(
            search_step=search_step,
            query=query,
            source_kind=QueryGroundingKind.QUESTION,
            source_step=0,
        )
    for previous_step in trajectory.steps[:step_offset]:
        observation = previous_step.observation
        if observation is None:
            continue
        source_step = previous_step.next_state.current_step
        for document in observation.documents:
            if query in document.title:
                return SearchQueryGrounding(
                    search_step=search_step,
                    query=query,
                    source_kind=QueryGroundingKind.OBSERVATION_TITLE,
                    source_step=source_step,
                    document_title=document.title,
                )
            for sentence in document.sentences:
                if query in sentence.text:
                    return SearchQueryGrounding(
                        search_step=search_step,
                        query=query,
                        source_kind=QueryGroundingKind.OBSERVATION_SENTENCE,
                        source_step=source_step,
                        document_title=document.title,
                        evidence_id=sentence.evidence_id,
                    )
    return None


def _query_quality(
    canonical: CanonicalSFTTrajectory,
) -> tuple[
    tuple[SearchQueryGrounding, ...],
    SFTQualityRejectionReason | None,
    str | None,
]:
    """重新验证每个Search Query的来源与重复行为。"""
    question = canonical.trajectory.initial_state.question
    groundings: list[SearchQueryGrounding] = []
    seen_queries: set[str] = set()
    for offset, step in enumerate(canonical.trajectory.steps):
        if not isinstance(step.action, SearchAction):
            continue
        query = step.action.query
        search_step = offset + 1
        if query in seen_queries:
            return (
                tuple(groundings),
                SFTQualityRejectionReason.DUPLICATE_SEARCH_QUERY,
                f"trajectory step {search_step} repeats an earlier Query.",
            )
        seen_queries.add(query)
        if not groundings:
            if query != question:
                return (
                    tuple(groundings),
                    SFTQualityRejectionReason.FIRST_QUERY_NOT_ORIGINAL,
                    "the first Search Query is not the original question.",
                )
            groundings.append(
                SearchQueryGrounding(
                    search_step=search_step,
                    query=query,
                    source_kind=QueryGroundingKind.ORIGINAL_QUESTION,
                    source_step=0,
                )
            )
            continue
        grounding = _find_later_query_grounding(
            canonical,
            step_offset=offset,
            query=query,
        )
        if grounding is None:
            return (
                tuple(groundings),
                SFTQualityRejectionReason.UNGROUNDED_SEARCH_QUERY,
                f"trajectory step {search_step} Query has no visible source.",
            )
        groundings.append(grounding)
    return tuple(groundings), None, None


def filter_heuristic_sft_trajectory(
    canonical: CanonicalSFTTrajectory,
    *,
    gold_answer: str,
    gold_evidence: Iterable[EvidenceId],
    tokenizer: ChatTemplateTokenizer,
    max_length: int = 2048,
) -> SFTQualityResult:
    """独立复查启发式Canonical轨迹，并生成可直接训练的Token样本。"""
    if not isinstance(canonical, CanonicalSFTTrajectory):
        raise TypeError("canonical must be a CanonicalSFTTrajectory.")
    if canonical.source.builder != HEURISTIC_BUILDER_NAME:
        raise ValueError(f"canonical builder must be {HEURISTIC_BUILDER_NAME}.")
    normalized_gold = _normalize_gold_evidence(gold_evidence)
    final_state = canonical.trajectory.current_state
    assert final_state.final_answer is not None

    answer_em = float(exact_match_score(final_state.final_answer, gold_answer))
    answer_f1, _, _ = answer_f1_score(final_state.final_answer, gold_answer)
    evidence_lookup = _evidence_id_to_coordinate(canonical)
    predicted_evidence = tuple(
        evidence_lookup[evidence_id]
        for evidence_id in final_state.cited_evidence
    )
    evidence = evidence_scores(predicted_evidence, normalized_gold)

    if answer_em != 1.0:
        return SFTQualityResult(
            canonical,
            SFTQualityRejectionReason.ANSWER_MISMATCH,
            "final answer does not exactly match Gold after normalization.",
            answer_em,
            answer_f1,
            evidence.em,
            evidence.f1,
        )
    if evidence.em != 1.0:
        return SFTQualityResult(
            canonical,
            SFTQualityRejectionReason.EVIDENCE_MISMATCH,
            "cited Evidence coordinates do not exactly match Gold.",
            answer_em,
            answer_f1,
            evidence.em,
            evidence.f1,
        )

    groundings, query_rejection, query_detail = _query_quality(canonical)
    if query_rejection is not None:
        assert query_detail is not None
        return SFTQualityResult(
            canonical,
            query_rejection,
            query_detail,
            answer_em,
            answer_f1,
            evidence.em,
            evidence.f1,
            query_groundings=groundings,
        )

    tokenized: list[TokenizedSFTExample] = []
    for example in expand_sft_decision_examples(canonical):
        try:
            tokenized.append(
                tokenize_sft_decision_example(
                    example,
                    tokenizer,
                    max_length=max_length,
                )
            )
        except SFTSequenceTooLongError as error:
            return SFTQualityResult(
                canonical,
                SFTQualityRejectionReason.EXAMPLE_TOO_LONG,
                f"{example.example_id}: {error}",
                answer_em,
                answer_f1,
                evidence.em,
                evidence.f1,
                query_groundings=groundings,
                tokenized_examples=tuple(tokenized),
            )

    return SFTQualityResult(
        canonical,
        None,
        None,
        answer_em,
        answer_f1,
        evidence.em,
        evidence.f1,
        query_groundings=groundings,
        tokenized_examples=tuple(tokenized),
    )
