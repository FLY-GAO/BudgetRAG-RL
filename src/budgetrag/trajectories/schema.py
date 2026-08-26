"""可验证、可追溯的Agent Trajectory Schema和稳定JSON表示。"""

import json
from dataclasses import dataclass, field, replace

from budgetrag.environment.actions import SearchAction
from budgetrag.environment.episode import EpisodeState
from budgetrag.environment.loop import AgentStepResult, StepOutcome
from budgetrag.environment.observation import SearchObservation


TRAJECTORY_SCHEMA_VERSION = 1


def _validate_step_continuity(
    previous_state: EpisodeState,
    step: AgentStepResult,
) -> None:
    """验证单步结果确实从上一状态连续演进而来。"""
    if previous_state.is_terminated:
        raise ValueError("trajectory cannot continue after termination.")

    next_state = step.next_state
    if next_state.question != previous_state.question:
        raise ValueError("step changed the episode question.")
    if next_state.max_search_calls != previous_state.max_search_calls:
        raise ValueError("step changed the search budget.")
    if next_state.current_step != previous_state.current_step + 1:
        raise ValueError("trajectory step indexes must be contiguous.")

    expected_search_calls = previous_state.search_calls_used
    expected_history = previous_state.search_history
    expected_evidence = previous_state.seen_evidence_ids
    if step.outcome == StepOutcome.SEARCHED:
        if not isinstance(step.action, SearchAction) or step.observation is None:
            raise ValueError("SEARCHED step is missing action or observation.")
        expected_search_calls += 1
        expected_history += (step.action.query,)
        expected_evidence |= step.observation.evidence_ids

    if next_state.search_calls_used != expected_search_calls:
        raise ValueError("step has an inconsistent search call count.")
    if next_state.search_history != expected_history:
        raise ValueError("step has an inconsistent search history.")
    if next_state.seen_evidence_ids != expected_evidence:
        raise ValueError("step has an inconsistent seen evidence set.")


def _state_payload(state: EpisodeState) -> dict[str, object]:
    """把不可变State转换为字段顺序稳定的JSON对象。"""
    return {
        "question": state.question,
        "max_search_calls": state.max_search_calls,
        "search_calls_used": state.search_calls_used,
        "remaining_search_budget": state.remaining_search_budget,
        "current_step": state.current_step,
        "search_history": list(state.search_history),
        # frozenset无稳定迭代顺序，写JSON前必须排序。
        "seen_evidence_ids": sorted(state.seen_evidence_ids),
        "final_answer": state.final_answer,
        "cited_evidence": list(state.cited_evidence),
        "termination_reason": (
            state.termination_reason.value
            if state.termination_reason is not None
            else None
        ),
    }


def _observation_payload(observation: SearchObservation) -> dict[str, object]:
    """完整保留Retriever排名和Agent可见句子，支持Evidence追溯。"""
    return {
        "query": observation.query,
        "documents": [
            {
                "rank": document.rank,
                "score": document.score,
                "doc_id": document.doc_id,
                "title": document.title,
                "sentences": [
                    {
                        "sent_id": sentence.sent_id,
                        "evidence_id": sentence.evidence_id,
                        "text": sentence.text,
                    }
                    for sentence in document.sentences
                ],
            }
            for document in observation.documents
        ],
    }


def _step_payload(step: AgentStepResult) -> dict[str, object]:
    """把统一Step结果转换为不丢失原始输出和错误信息的JSON对象。"""
    return {
        "step_index": step.next_state.current_step,
        "raw_text": step.raw_text,
        "outcome": step.outcome.value,
        "action": step.action.to_payload() if step.action is not None else None,
        "observation": (
            _observation_payload(step.observation)
            if step.observation is not None
            else None
        ),
        "error": (
            {"code": step.error_code, "message": step.error_message}
            if step.error_code is not None
            else None
        ),
        "state_after": _state_payload(step.next_state),
    }


@dataclass(frozen=True, slots=True)
class Trajectory:
    """一道问题从初始State到当前State的不可变、连续轨迹。"""

    sample_id: str
    top_k: int
    initial_state: EpisodeState
    steps: tuple[AgentStepResult, ...] = ()
    schema_version: int = field(
        default=TRAJECTORY_SCHEMA_VERSION,
        init=False,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.sample_id, str) or not self.sample_id.strip():
            raise ValueError("sample_id must be a non-empty string.")
        object.__setattr__(self, "sample_id", self.sample_id.strip())
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int):
            raise TypeError("top_k must be an integer.")
        if self.top_k <= 0:
            raise ValueError("top_k must be positive.")
        if not isinstance(self.initial_state, EpisodeState):
            raise TypeError("initial_state must be an EpisodeState.")
        if (
            self.initial_state.current_step != 0
            or self.initial_state.search_calls_used != 0
            or self.initial_state.is_terminated
        ):
            raise ValueError("initial_state must be a clean episode start.")
        if not isinstance(self.steps, tuple):
            raise TypeError("steps must be a tuple.")

        previous_state = self.initial_state
        for step in self.steps:
            if not isinstance(step, AgentStepResult):
                raise TypeError("every step must be an AgentStepResult.")
            _validate_step_continuity(previous_state, step)
            previous_state = step.next_state

    @property
    def current_state(self) -> EpisodeState:
        """返回最后一步后的State；空轨迹返回初始State。"""
        return self.steps[-1].next_state if self.steps else self.initial_state

    @property
    def is_terminated(self) -> bool:
        """表示轨迹是否已经到达终态。"""
        return self.current_state.is_terminated

    def append(self, step: AgentStepResult) -> "Trajectory":
        """返回追加一步后的新Trajectory，旧轨迹保持不变。"""
        return replace(self, steps=self.steps + (step,))

    def to_payload(self) -> dict[str, object]:
        """返回包含配置、每一步和最终State的版本化JSON对象。"""
        return {
            "schema_version": self.schema_version,
            "sample_id": self.sample_id,
            "config": {
                "top_k": self.top_k,
                "max_search_calls": self.initial_state.max_search_calls,
            },
            "initial_state": _state_payload(self.initial_state),
            "steps": [_step_payload(step) for step in self.steps],
            # final_state由当前轨迹推导，不单独存储另一份可变来源。
            "final_state": _state_payload(self.current_state),
        }

    def to_json(self) -> str:
        """序列化为紧凑且键顺序稳定的JSON，便于哈希和逐行保存。"""
        return json.dumps(
            self.to_payload(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
