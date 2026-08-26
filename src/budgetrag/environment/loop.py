"""把原始模型文本接入Parser、状态转移和终止处理。"""

from dataclasses import dataclass, replace
from enum import StrEnum

from budgetrag.environment.action_parser import parse_action
from budgetrag.environment.actions import AgentAction, AnswerAction, SearchAction
from budgetrag.environment.episode import EpisodeState, TerminationReason
from budgetrag.environment.observation import SearchObservation
from budgetrag.environment.transitions import (
    UnknownEvidenceError,
    apply_answer,
    apply_search,
)
from budgetrag.retrieval.bm25 import BM25Index


class StepOutcome(StrEnum):
    """一次Agent输出经过Environment处理后的结果类别。"""

    SEARCHED = "searched"
    ANSWERED = "answered"
    INVALID_ACTION = "invalid_action"
    SEARCH_BUDGET_EXCEEDED = "search_budget_exceeded"


class EnvironmentStepErrorCode(StrEnum):
    """通过Schema后仍可能出现的Environment语义错误。"""

    UNKNOWN_EVIDENCE = "unknown_evidence"
    SEARCH_BUDGET_EXCEEDED = "search_budget_exceeded"


@dataclass(frozen=True, slots=True)
class AgentStepResult:
    """统一保存成功动作或可预期Agent错误产生的单步结果。"""

    raw_text: str
    outcome: StepOutcome
    next_state: EpisodeState
    action: AgentAction | None = None
    observation: SearchObservation | None = None
    error_code: str | None = None
    error_message: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.raw_text, str):
            raise TypeError("raw_text must be a string.")
        has_error = self.error_code is not None or self.error_message is not None
        if (self.error_code is None) != (self.error_message is None):
            raise ValueError("error_code and error_message must appear together.")

        if self.outcome == StepOutcome.SEARCHED:
            if not isinstance(self.action, SearchAction):
                raise ValueError("SEARCHED result requires a SearchAction.")
            if self.observation is None or has_error or self.next_state.is_terminated:
                raise ValueError("SEARCHED result has inconsistent fields.")
        elif self.outcome == StepOutcome.ANSWERED:
            if not isinstance(self.action, AnswerAction):
                raise ValueError("ANSWERED result requires an AnswerAction.")
            if self.observation is not None or has_error:
                raise ValueError("ANSWERED result has inconsistent fields.")
            if self.next_state.termination_reason != TerminationReason.ANSWERED:
                raise ValueError("ANSWERED result requires an ANSWERED state.")
        elif self.outcome == StepOutcome.INVALID_ACTION:
            if self.observation is not None or not has_error:
                raise ValueError("INVALID_ACTION result requires only an error.")
            if self.next_state.termination_reason != TerminationReason.INVALID_ACTION:
                raise ValueError("INVALID_ACTION result requires matching state.")
        elif self.outcome == StepOutcome.SEARCH_BUDGET_EXCEEDED:
            if not isinstance(self.action, SearchAction):
                raise ValueError("budget error requires a SearchAction.")
            if self.observation is not None or not has_error:
                raise ValueError("budget error result has inconsistent fields.")
            if (
                self.next_state.termination_reason
                != TerminationReason.SEARCH_BUDGET_EXCEEDED
            ):
                raise ValueError("budget error result requires matching state.")
        else:
            raise ValueError("unknown step outcome.")


def _terminate_with_error(
    state: EpisodeState,
    reason: TerminationReason,
) -> EpisodeState:
    """记录一次失败动作并创建不含答案的终态。"""
    return replace(
        state,
        current_step=state.current_step + 1,
        termination_reason=reason,
    )


def step_from_text(
    state: EpisodeState,
    raw_text: str,
    index: BM25Index,
    *,
    top_k: int,
) -> AgentStepResult:
    """处理一段模型输出，并保证预期Agent错误不会逃逸中断Rollout。

    已终止State、错误Python类型或非法Top-K属于调用方程序错误，仍允许底层
    异常尽早暴露；模型生成的格式错误、超预算搜索和伪造Evidence则转换为
    带稳定错误码的终态，供Trajectory、指标和Reward继续使用。
    """
    if not isinstance(state, EpisodeState):
        raise TypeError("state must be an EpisodeState.")
    if state.is_terminated:
        raise ValueError("cannot step after the episode has terminated.")
    if not isinstance(index, BM25Index):
        raise TypeError("index must be a BM25Index.")

    parsed = parse_action(raw_text)
    if not parsed.is_valid:
        assert parsed.error is not None
        next_state = _terminate_with_error(state, TerminationReason.INVALID_ACTION)
        return AgentStepResult(
            raw_text=raw_text,
            outcome=StepOutcome.INVALID_ACTION,
            next_state=next_state,
            error_code=parsed.error.code.value,
            error_message=parsed.error.message,
        )

    assert parsed.action is not None
    action = parsed.action
    if isinstance(action, SearchAction):
        if not state.can_search:
            next_state = _terminate_with_error(
                state,
                TerminationReason.SEARCH_BUDGET_EXCEEDED,
            )
            return AgentStepResult(
                raw_text=raw_text,
                outcome=StepOutcome.SEARCH_BUDGET_EXCEEDED,
                next_state=next_state,
                action=action,
                error_code=EnvironmentStepErrorCode.SEARCH_BUDGET_EXCEEDED.value,
                error_message="search requested without remaining budget.",
            )

        search_result = apply_search(state, action, index, top_k=top_k)
        return AgentStepResult(
            raw_text=raw_text,
            outcome=StepOutcome.SEARCHED,
            next_state=search_result.next_state,
            action=action,
            observation=search_result.observation,
        )

    try:
        next_state = apply_answer(state, action)
    except UnknownEvidenceError as error:
        invalid_state = _terminate_with_error(
            state,
            TerminationReason.INVALID_ACTION,
        )
        return AgentStepResult(
            raw_text=raw_text,
            outcome=StepOutcome.INVALID_ACTION,
            next_state=invalid_state,
            action=action,
            error_code=EnvironmentStepErrorCode.UNKNOWN_EVIDENCE.value,
            error_message=str(error),
        )

    return AgentStepResult(
        raw_text=raw_text,
        outcome=StepOutcome.ANSWERED,
        next_state=next_state,
        action=action,
    )
