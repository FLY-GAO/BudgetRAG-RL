"""Agent动作对Episode State产生的确定性状态转移。"""

from dataclasses import dataclass, replace

from budgetrag.environment.actions import AnswerAction, SearchAction
from budgetrag.environment.episode import EpisodeState, TerminationReason
from budgetrag.environment.observation import (
    SearchObservation,
    build_search_observation,
)
from budgetrag.retrieval.bm25 import BM25Index


@dataclass(frozen=True, slots=True)
class SearchStepResult:
    """一次成功Search产生的Observation和新状态。"""

    observation: SearchObservation
    next_state: EpisodeState


class UnknownEvidenceError(ValueError):
    """Answer引用了当前Episode从未观察到的Evidence ID。"""

    def __init__(self, evidence_ids: tuple[str, ...]) -> None:
        self.evidence_ids = evidence_ids
        super().__init__(
            "answer cites unseen evidence IDs: " + ", ".join(evidence_ids)
        )


def apply_search(
    state: EpisodeState,
    action: SearchAction,
    index: BM25Index,
    *,
    top_k: int,
) -> SearchStepResult:
    """执行一次仍在预算内的Search，并返回不可变的新状态。

    本函数只处理已经通过Parser和预算检查的合法Search路径。已终止或无预算
    状态在这里视为调用方错误；下一层Agent Loop会把这些预期Agent错误转换
    为可记录的终止原因，而不是让它们逃逸并中断Rollout。

    检索和Observation构造全部成功后才使用``dataclasses.replace``创建新状态，
    因此任何中途失败都不会部分修改旧状态。
    """
    if not isinstance(state, EpisodeState):
        raise TypeError("state must be an EpisodeState.")
    if not isinstance(action, SearchAction):
        raise TypeError("action must be a SearchAction.")
    if not isinstance(index, BM25Index):
        raise TypeError("index must be a BM25Index.")
    if state.is_terminated:
        raise ValueError("cannot search after the episode has terminated.")
    if not state.can_search:
        raise ValueError("cannot search without remaining search budget.")

    search_results = index.search(action.query, top_k=top_k)
    observation = build_search_observation(action, search_results)
    next_state = replace(
        state,
        search_calls_used=state.search_calls_used + 1,
        current_step=state.current_step + 1,
        search_history=state.search_history + (action.query,),
        seen_evidence_ids=state.seen_evidence_ids | observation.evidence_ids,
    )
    return SearchStepResult(observation=observation, next_state=next_state)


def apply_answer(state: EpisodeState, action: AnswerAction) -> EpisodeState:
    """验证Evidence并把未终止Episode转换为正常回答终态。

    Answer不消耗Search Budget。重复Evidence按照Agent首次引用顺序去重；这样
    不会靠重复同一ID制造多条证据，也不会因为简单重复让格式正确的回答失败。
    未见Evidence属于Environment语义错误，使用专门异常交给上层Agent Loop
    转换为可记录的Invalid Action终态。
    """
    if not isinstance(state, EpisodeState):
        raise TypeError("state must be an EpisodeState.")
    if not isinstance(action, AnswerAction):
        raise TypeError("action must be an AnswerAction.")
    if state.is_terminated:
        raise ValueError("cannot answer after the episode has terminated.")

    deduplicated_evidence = tuple(dict.fromkeys(action.evidence))
    unseen_evidence = tuple(
        evidence_id
        for evidence_id in deduplicated_evidence
        if evidence_id not in state.seen_evidence_ids
    )
    if unseen_evidence:
        raise UnknownEvidenceError(unseen_evidence)

    return replace(
        state,
        current_step=state.current_step + 1,
        final_answer=action.answer,
        cited_evidence=deduplicated_evidence,
        termination_reason=TerminationReason.ANSWERED,
    )
