"""用Gold后连接构造可追溯的启发式SFT正向轨迹。"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from budgetrag.environment.actions import AnswerAction, SearchAction, serialize_action
from budgetrag.environment.episode import EpisodeState, TerminationReason
from budgetrag.environment.loop import StepOutcome, step_from_text
from budgetrag.environment.observation import SearchObservation
from budgetrag.evaluation.evidence_metrics import EvidenceId
from budgetrag.retrieval.bm25 import BM25Index
from budgetrag.training.sft_schema import CanonicalSFTTrajectory, SFTSource
from budgetrag.trajectories.schema import Trajectory


HEURISTIC_BUILDER_NAME = "heuristic_gold_v1"


class HeuristicRejectionReason(StrEnum):
    """第一版构造器会显式统计的拒绝原因。"""

    INCOMPLETE_EVIDENCE_AFTER_ORIGINAL_QUERY = (
        "incomplete_evidence_after_original_query"
    )
    NO_GROUNDED_SECOND_QUERY = "no_grounded_second_query"
    MULTIPLE_GROUNDED_SECOND_QUERIES = "multiple_grounded_second_queries"
    INCOMPLETE_EVIDENCE_AFTER_SECOND_QUERY = (
        "incomplete_evidence_after_second_query"
    )


class QuerySourceKind(StrEnum):
    """第二Query候选允许使用的可见文本来源。"""

    QUESTION = "question"
    OBSERVATION_TITLE = "observation_title"
    OBSERVATION_SENTENCE = "observation_sentence"


@dataclass(frozen=True, slots=True)
class QueryProvenance:
    """证明一段Query文字确实存在于模型已经可见的输入中。"""

    source_kind: QuerySourceKind
    matched_text: str
    source_text: str
    start: int
    end: int
    trajectory_step: int
    document_rank: int | None = None
    document_title: str | None = None
    evidence_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.source_kind, QuerySourceKind):
            raise TypeError("source_kind must be a QuerySourceKind.")
        if not isinstance(self.source_text, str) or not self.source_text:
            raise ValueError("source_text must be a non-empty string.")
        if not isinstance(self.matched_text, str) or not self.matched_text:
            raise ValueError("matched_text must be a non-empty string.")
        for field_name, value in (("start", self.start), ("end", self.end)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an integer.")
        if not 0 <= self.start < self.end <= len(self.source_text):
            raise ValueError("start/end must select a non-empty source_text span.")
        if self.source_text[self.start : self.end] != self.matched_text:
            raise ValueError("matched_text must exactly equal the selected source span.")
        if (
            isinstance(self.trajectory_step, bool)
            or not isinstance(self.trajectory_step, int)
            or self.trajectory_step < 0
        ):
            raise ValueError("trajectory_step must be a non-negative integer.")

        if self.source_kind == QuerySourceKind.QUESTION:
            if self.trajectory_step != 0:
                raise ValueError("Question provenance must use trajectory_step=0.")
            if any(
                value is not None
                for value in (
                    self.document_rank,
                    self.document_title,
                    self.evidence_id,
                )
            ):
                raise ValueError("Question provenance must not contain document fields.")
            return

        if (
            isinstance(self.document_rank, bool)
            or not isinstance(self.document_rank, int)
            or self.document_rank <= 0
        ):
            raise ValueError("Observation provenance requires a positive document rank.")
        if not isinstance(self.document_title, str) or not self.document_title:
            raise ValueError("Observation provenance requires a document title.")
        if self.trajectory_step <= 0:
            raise ValueError("Observation provenance requires a positive step number.")
        if self.source_kind == QuerySourceKind.OBSERVATION_SENTENCE:
            if not isinstance(self.evidence_id, str) or not self.evidence_id:
                raise ValueError("Sentence provenance requires an evidence ID.")
        elif self.evidence_id is not None:
            raise ValueError("Title provenance must not contain an evidence ID.")


@dataclass(frozen=True, slots=True)
class SecondQueryCandidate:
    """一个由可见文本支撑、但尚未执行检索的第二Query候选。"""

    query: str
    missing_gold_title: str
    provenance: QueryProvenance

    def __post_init__(self) -> None:
        if not isinstance(self.provenance, QueryProvenance):
            raise TypeError("provenance must be a QueryProvenance.")
        if self.query != self.provenance.matched_text:
            raise ValueError("query must exactly equal the provenance matched text.")
        if not isinstance(self.missing_gold_title, str) or not self.missing_gold_title:
            raise ValueError("missing_gold_title must be a non-empty string.")
        if self.query.casefold() != self.missing_gold_title.casefold():
            raise ValueError("query may only change the visible casing of the Gold title.")


@dataclass(frozen=True, slots=True)
class SecondQueryCandidateResult:
    """保存可安全尝试的候选，以及当前没有可见来源的缺失标题。"""

    candidates: tuple[SecondQueryCandidate, ...]
    ungrounded_missing_titles: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.candidates, tuple):
            raise TypeError("candidates must be a tuple.")
        if not isinstance(self.ungrounded_missing_titles, tuple):
            raise TypeError("ungrounded_missing_titles must be a tuple.")
        if any(
            not isinstance(candidate, SecondQueryCandidate)
            for candidate in self.candidates
        ):
            raise TypeError("every candidate must be a SecondQueryCandidate.")
        if any(
            not isinstance(title, str) or not title
            for title in self.ungrounded_missing_titles
        ):
            raise ValueError("every ungrounded title must be a non-empty string.")
        candidate_titles = [item.missing_gold_title for item in self.candidates]
        if len(candidate_titles) != len(set(candidate_titles)):
            raise ValueError("candidate titles must be unique.")
        if len(self.ungrounded_missing_titles) != len(
            set(self.ungrounded_missing_titles)
        ):
            raise ValueError("ungrounded titles must be unique.")
        if set(candidate_titles) & set(self.ungrounded_missing_titles):
            raise ValueError("a missing title cannot be grounded and ungrounded.")


@dataclass(frozen=True, slots=True)
class HeuristicBuildResult:
    """保存一次构造的成功结果，或带诊断信息的拒绝结果。

    无论成功还是拒绝，``trajectory``都保留已经真实执行的原问题Search。
    成功时它还包含最终Answer并被Canonical Schema包装；拒绝时保留活动轨迹
    和缺失Gold坐标，便于后续生成第二Query或统计失败原因。
    """

    source: SFTSource
    trajectory: Trajectory
    canonical_trajectory: CanonicalSFTTrajectory | None
    rejection_reason: HeuristicRejectionReason | None
    missing_gold_evidence: tuple[EvidenceId, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.source, SFTSource):
            raise TypeError("source must be an SFTSource.")
        if not isinstance(self.trajectory, Trajectory):
            raise TypeError("trajectory must be a Trajectory.")
        if self.source.sample_id != self.trajectory.sample_id:
            raise ValueError("source.sample_id must match trajectory.sample_id.")
        accepted = self.canonical_trajectory is not None
        rejected = self.rejection_reason is not None
        if accepted == rejected:
            raise ValueError("result must be exactly one of accepted or rejected.")

        if accepted:
            if self.missing_gold_evidence:
                raise ValueError("accepted result must not have missing evidence.")
            if self.canonical_trajectory.source != self.source:
                raise ValueError("canonical source must match result source.")
            if self.canonical_trajectory.trajectory != self.trajectory:
                raise ValueError("canonical trajectory must match result trajectory.")
        else:
            if not isinstance(self.rejection_reason, HeuristicRejectionReason):
                raise TypeError(
                    "rejection_reason must be a HeuristicRejectionReason."
                )
            if not self.missing_gold_evidence:
                raise ValueError("rejected result must record missing evidence.")
            if self.trajectory.is_terminated:
                raise ValueError("rejected partial trajectory must remain active.")

            one_search_reasons = {
                HeuristicRejectionReason.INCOMPLETE_EVIDENCE_AFTER_ORIGINAL_QUERY,
                HeuristicRejectionReason.NO_GROUNDED_SECOND_QUERY,
                HeuristicRejectionReason.MULTIPLE_GROUNDED_SECOND_QUERIES,
            }
            expected_steps = 1 if self.rejection_reason in one_search_reasons else 2
            if len(self.trajectory.steps) != expected_steps:
                raise ValueError(
                    "rejection reason does not match the number of Search steps."
                )

    @property
    def is_accepted(self) -> bool:
        """表示当前样本是否已形成可进入后续处理的Canonical轨迹。"""
        return self.canonical_trajectory is not None


def _normalize_gold_evidence(
    gold_evidence: Iterable[EvidenceId],
) -> tuple[EvidenceId, ...]:
    """严格校验Gold坐标并按稳定顺序去重。"""
    if isinstance(gold_evidence, (str, bytes)):
        raise TypeError("gold_evidence must be an iterable of (title, sent_id).")

    normalized: list[EvidenceId] = []
    for coordinate in gold_evidence:
        if not isinstance(coordinate, tuple) or len(coordinate) != 2:
            raise TypeError("every Gold evidence item must be a (title, sent_id) tuple.")
        title, sent_id = coordinate
        if not isinstance(title, str) or not title.strip():
            raise ValueError("every Gold evidence title must be non-empty.")
        if isinstance(sent_id, bool) or not isinstance(sent_id, int):
            raise TypeError("every Gold sent_id must be an integer.")
        if sent_id < 0:
            raise ValueError("every Gold sent_id must not be negative.")
        normalized.append((title, sent_id))

    if not normalized:
        raise ValueError("gold_evidence must not be empty.")
    # Supporting Facts按集合评价；先去重再排序，避免原始标注顺序改变轨迹ID。
    return tuple(sorted(set(normalized)))


def _visible_evidence_lookup(
    observation: SearchObservation,
) -> dict[EvidenceId, str]:
    """建立Agent可见坐标到稳定Evidence ID的映射。"""
    lookup: dict[EvidenceId, str] = {}
    for document in observation.documents:
        for sentence in document.sentences:
            coordinate = (document.title, sentence.sent_id)
            if coordinate in lookup:
                raise ValueError(f"duplicate visible evidence coordinate: {coordinate}")
            lookup[coordinate] = sentence.evidence_id
    return lookup


def _trajectory_visible_evidence_lookup(
    trajectory: Trajectory,
) -> dict[EvidenceId, str]:
    """合并轨迹中所有Search Observation的可见Evidence映射。"""
    lookup: dict[EvidenceId, str] = {}
    for step in trajectory.steps:
        if step.observation is None:
            continue
        for coordinate, evidence_id in _visible_evidence_lookup(
            step.observation
        ).items():
            existing = lookup.get(coordinate)
            if existing is not None and existing != evidence_id:
                raise ValueError(
                    f"evidence coordinate maps to conflicting IDs: {coordinate}"
                )
            lookup[coordinate] = evidence_id
    return lookup


def _match_visible_span(
    source_text: str,
    missing_title: str,
    *,
    source_kind: QuerySourceKind,
    trajectory_step: int,
    document_rank: int | None = None,
    document_title: str | None = None,
    evidence_id: str | None = None,
) -> QueryProvenance | None:
    """在一段可见文本中查找Gold标题的完整字面形式。

    ``re.escape``保证标题中的括号、句点等字符按普通文字匹配；忽略大小写只
    允许复用可见文本中的大小写形式，不做别名、缩写或语义推断。
    """
    match = re.search(re.escape(missing_title), source_text, flags=re.IGNORECASE)
    if match is None:
        return None
    return QueryProvenance(
        source_kind=source_kind,
        matched_text=source_text[match.start() : match.end()],
        source_text=source_text,
        start=match.start(),
        end=match.end(),
        trajectory_step=trajectory_step,
        document_rank=document_rank,
        document_title=document_title,
        evidence_id=evidence_id,
    )


def derive_second_query_candidates(
    result: HeuristicBuildResult,
) -> SecondQueryCandidateResult:
    """从一次Search拒绝结果中派生有可见来源的实体Query候选。

    当前v1只接受“缺失Gold标题的完整字面形式”作为候选实体，并按Question、
    Observation标题、Observation句子的顺序寻找首次可见位置。本函数不调用
    Retriever；候选是否真正补齐证据由下一阶段的第二次Search负责验证。
    """
    if not isinstance(result, HeuristicBuildResult):
        raise TypeError("result must be a HeuristicBuildResult.")
    if result.is_accepted:
        raise ValueError("second Query candidates require a rejected result.")
    if (
        result.rejection_reason
        != HeuristicRejectionReason.INCOMPLETE_EVIDENCE_AFTER_ORIGINAL_QUERY
    ):
        raise ValueError("result is not an original-query evidence rejection.")
    if len(result.trajectory.steps) != 1:
        raise ValueError("candidate derivation requires exactly one Search step.")
    search_step = result.trajectory.steps[0]
    if search_step.outcome != StepOutcome.SEARCHED or search_step.observation is None:
        raise ValueError("candidate derivation requires a successful Search.")

    missing_titles = tuple(
        sorted({title for title, _ in result.missing_gold_evidence})
    )
    question = result.trajectory.initial_state.question
    candidates: list[SecondQueryCandidate] = []
    ungrounded: list[str] = []
    for missing_title in missing_titles:
        provenance = _match_visible_span(
            question,
            missing_title,
            source_kind=QuerySourceKind.QUESTION,
            trajectory_step=0,
        )
        if provenance is None:
            for document in search_step.observation.documents:
                provenance = _match_visible_span(
                    document.title,
                    missing_title,
                    source_kind=QuerySourceKind.OBSERVATION_TITLE,
                    trajectory_step=1,
                    document_rank=document.rank,
                    document_title=document.title,
                )
                if provenance is not None:
                    break
                for sentence in document.sentences:
                    provenance = _match_visible_span(
                        sentence.text,
                        missing_title,
                        source_kind=QuerySourceKind.OBSERVATION_SENTENCE,
                        trajectory_step=1,
                        document_rank=document.rank,
                        document_title=document.title,
                        evidence_id=sentence.evidence_id,
                    )
                    if provenance is not None:
                        break
                if provenance is not None:
                    break

        if provenance is None:
            ungrounded.append(missing_title)
            continue
        candidates.append(
            SecondQueryCandidate(
                query=provenance.matched_text,
                missing_gold_title=missing_title,
                provenance=provenance,
            )
        )

    return SecondQueryCandidateResult(
        candidates=tuple(candidates),
        ungrounded_missing_titles=tuple(ungrounded),
    )


def build_one_search_sufficient_trajectory(
    *,
    source: SFTSource,
    question: str,
    gold_answer: str,
    gold_evidence: Iterable[EvidenceId],
    index: BM25Index,
    top_k: int = 5,
    max_search_calls: int = 2,
) -> HeuristicBuildResult:
    """构造“原问题Search后证据充分则Answer”的最小SFT路径。

    执行顺序刻意固定为“先检索、后看Gold”：Search Query只来自``question``，
    Gold坐标只用于检查Observation是否覆盖回答所需证据。若覆盖不完整，本函数
    返回可审计的拒绝结果，不生成Answer，也不使用隐藏Gold改写第二Query。
    """
    if not isinstance(source, SFTSource):
        raise TypeError("source must be an SFTSource.")
    if source.builder != HEURISTIC_BUILDER_NAME:
        raise ValueError(f"source.builder must be {HEURISTIC_BUILDER_NAME}.")
    if isinstance(max_search_calls, bool) or not isinstance(max_search_calls, int):
        raise TypeError("max_search_calls must be an integer.")
    if max_search_calls != 2:
        raise ValueError("heuristic_gold_v1 requires max_search_calls=2.")
    normalized_gold = _normalize_gold_evidence(gold_evidence)

    trajectory = Trajectory(
        sample_id=source.sample_id,
        top_k=top_k,
        initial_state=EpisodeState.start(question, max_search_calls),
    )
    # 复用严格Action Serializer和Environment，避免数据构造器生成一种训练协议、
    # 推理Agent再使用另一种协议。
    search_text = serialize_action(SearchAction(question))
    search_step = step_from_text(
        trajectory.current_state,
        search_text,
        index,
        top_k=top_k,
    )
    if search_step.outcome != StepOutcome.SEARCHED or search_step.observation is None:
        raise RuntimeError("canonical original-question Search unexpectedly failed.")
    trajectory = trajectory.append(search_step)

    visible_lookup = _visible_evidence_lookup(search_step.observation)
    missing = tuple(
        coordinate
        for coordinate in normalized_gold
        if coordinate not in visible_lookup
    )
    if missing:
        return HeuristicBuildResult(
            source=source,
            trajectory=trajectory,
            canonical_trajectory=None,
            rejection_reason=(
                HeuristicRejectionReason.INCOMPLETE_EVIDENCE_AFTER_ORIGINAL_QUERY
            ),
            missing_gold_evidence=missing,
        )

    # Answer只引用已经进入Observation的Gold句子ID；Environment会再次拒绝任何
    # 未见Evidence，形成构造器检查之外的第二层防线。
    cited_evidence = tuple(visible_lookup[item] for item in normalized_gold)
    answer_text = serialize_action(AnswerAction(gold_answer, cited_evidence))
    answer_step = step_from_text(
        trajectory.current_state,
        answer_text,
        index,
        top_k=top_k,
    )
    if (
        answer_step.outcome != StepOutcome.ANSWERED
        or answer_step.next_state.termination_reason != TerminationReason.ANSWERED
    ):
        raise RuntimeError("canonical Gold Answer unexpectedly failed.")
    trajectory = trajectory.append(answer_step)
    canonical = CanonicalSFTTrajectory(source=source, trajectory=trajectory)
    return HeuristicBuildResult(
        source=source,
        trajectory=trajectory,
        canonical_trajectory=canonical,
        rejection_reason=None,
    )


def continue_with_second_search(
    *,
    result: HeuristicBuildResult,
    gold_answer: str,
    gold_evidence: Iterable[EvidenceId],
    index: BM25Index,
) -> HeuristicBuildResult:
    """用唯一有来源候选继续第二次Search，并再次执行Gold后连接。

    无候选或多候选时不执行Retriever，保留一次Search轨迹并返回稳定拒绝原因；
    恰好一个候选时通过现有Environment真实执行第二次Search。只有两次
    Observation合并后覆盖全部Gold Evidence，才会生成Answer和Canonical轨迹。
    """
    if not isinstance(result, HeuristicBuildResult):
        raise TypeError("result must be a HeuristicBuildResult.")
    if result.is_accepted:
        raise ValueError("second Search requires a rejected one-search result.")
    if (
        result.rejection_reason
        != HeuristicRejectionReason.INCOMPLETE_EVIDENCE_AFTER_ORIGINAL_QUERY
    ):
        raise ValueError("result is not ready for a second Search.")
    if not isinstance(index, BM25Index):
        raise TypeError("index must be a BM25Index.")

    normalized_gold = _normalize_gold_evidence(gold_evidence)
    first_visible = _trajectory_visible_evidence_lookup(result.trajectory)
    expected_first_missing = tuple(
        coordinate
        for coordinate in normalized_gold
        if coordinate not in first_visible
    )
    if expected_first_missing != result.missing_gold_evidence:
        raise ValueError("gold_evidence does not match the one-search result.")

    candidate_result = derive_second_query_candidates(result)
    if not candidate_result.candidates:
        return HeuristicBuildResult(
            source=result.source,
            trajectory=result.trajectory,
            canonical_trajectory=None,
            rejection_reason=HeuristicRejectionReason.NO_GROUNDED_SECOND_QUERY,
            missing_gold_evidence=result.missing_gold_evidence,
        )
    if len(candidate_result.candidates) != 1:
        return HeuristicBuildResult(
            source=result.source,
            trajectory=result.trajectory,
            canonical_trajectory=None,
            rejection_reason=(
                HeuristicRejectionReason.MULTIPLE_GROUNDED_SECOND_QUERIES
            ),
            missing_gold_evidence=result.missing_gold_evidence,
        )

    candidate = candidate_result.candidates[0]
    search_text = serialize_action(SearchAction(candidate.query))
    search_step = step_from_text(
        result.trajectory.current_state,
        search_text,
        index,
        top_k=result.trajectory.top_k,
    )
    if search_step.outcome != StepOutcome.SEARCHED or search_step.observation is None:
        raise RuntimeError("canonical grounded second Search unexpectedly failed.")
    trajectory = result.trajectory.append(search_step)

    visible_lookup = _trajectory_visible_evidence_lookup(trajectory)
    missing = tuple(
        coordinate
        for coordinate in normalized_gold
        if coordinate not in visible_lookup
    )
    if missing:
        return HeuristicBuildResult(
            source=result.source,
            trajectory=trajectory,
            canonical_trajectory=None,
            rejection_reason=(
                HeuristicRejectionReason.INCOMPLETE_EVIDENCE_AFTER_SECOND_QUERY
            ),
            missing_gold_evidence=missing,
        )

    cited_evidence = tuple(visible_lookup[item] for item in normalized_gold)
    answer_text = serialize_action(AnswerAction(gold_answer, cited_evidence))
    answer_step = step_from_text(
        trajectory.current_state,
        answer_text,
        index,
        top_k=trajectory.top_k,
    )
    if (
        answer_step.outcome != StepOutcome.ANSWERED
        or answer_step.next_state.termination_reason != TerminationReason.ANSWERED
    ):
        raise RuntimeError("canonical Gold Answer unexpectedly failed.")
    trajectory = trajectory.append(answer_step)
    canonical = CanonicalSFTTrajectory(
        source=result.source,
        trajectory=trajectory,
    )
    return HeuristicBuildResult(
        source=result.source,
        trajectory=trajectory,
        canonical_trajectory=canonical,
        rejection_reason=None,
    )
