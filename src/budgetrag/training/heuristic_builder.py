"""用Gold后连接构造可追溯的启发式SFT正向轨迹。"""

from __future__ import annotations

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


@dataclass(frozen=True, slots=True)
class HeuristicBuildResult:
    """保存一次构造的成功结果，或带诊断信息的拒绝结果。

    无论成功还是拒绝，``trajectory``都保留已经真实执行的原问题Search。
    成功时它还包含最终Answer并被Canonical Schema包装；拒绝时保留活动轨迹
    和缺失Gold坐标，便于后续生成第二Query或统计失败原因。
    """

    trajectory: Trajectory
    canonical_trajectory: CanonicalSFTTrajectory | None
    rejection_reason: HeuristicRejectionReason | None
    missing_gold_evidence: tuple[EvidenceId, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.trajectory, Trajectory):
            raise TypeError("trajectory must be a Trajectory.")
        accepted = self.canonical_trajectory is not None
        rejected = self.rejection_reason is not None
        if accepted == rejected:
            raise ValueError("result must be exactly one of accepted or rejected.")

        if accepted:
            if self.missing_gold_evidence:
                raise ValueError("accepted result must not have missing evidence.")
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
    if max_search_calls <= 0:
        raise ValueError("max_search_calls must be positive.")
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
        trajectory=trajectory,
        canonical_trajectory=canonical,
        rejection_reason=None,
    )
