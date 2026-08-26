"""单个Agent问题的状态、搜索预算和终止原因。"""

from dataclasses import dataclass
from enum import StrEnum


class TerminationReason(StrEnum):
    """第一版Agent Loop允许记录的终止原因。"""

    ANSWERED = "answered"
    INVALID_ACTION = "invalid_action"
    SEARCH_BUDGET_EXCEEDED = "search_budget_exceeded"


@dataclass(frozen=True, slots=True)
class EpisodeState:
    """Environment在某一步结束后保存的不可变状态快照。

    搜索预算只限制Search次数，不限制Answer。因此当
    ``remaining_search_budget`` 等于0时，Episode仍可保持未终止，等待Agent
    输出最终答案；只有继续请求Search才属于超预算动作。

    状态使用不可变tuple/frozenset，后续保存Trajectory时，旧步骤不会因为
    新动作修改同一个list或set而被连带改变。
    """

    question: str
    max_search_calls: int
    search_calls_used: int = 0
    current_step: int = 0
    search_history: tuple[str, ...] = ()
    seen_evidence_ids: frozenset[str] = frozenset()
    final_answer: str | None = None
    cited_evidence: tuple[str, ...] = ()
    termination_reason: TerminationReason | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.question, str) or not self.question.strip():
            raise ValueError("question must be a non-empty string.")
        object.__setattr__(self, "question", self.question.strip())

        for field_name, value in (
            ("max_search_calls", self.max_search_calls),
            ("search_calls_used", self.search_calls_used),
            ("current_step", self.current_step),
        ):
            # bool是int的子类，但True/False不应被误当成预算或步骤数。
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an integer.")
            if value < 0:
                raise ValueError(f"{field_name} must not be negative.")

        if self.search_calls_used > self.max_search_calls:
            raise ValueError("search_calls_used must not exceed max_search_calls.")
        if self.current_step < self.search_calls_used:
            raise ValueError("current_step must cover every completed search.")

        if not isinstance(self.search_history, tuple):
            raise TypeError("search_history must be a tuple of strings.")
        if len(self.search_history) != self.search_calls_used:
            raise ValueError("search_history length must equal search_calls_used.")
        if any(
            not isinstance(query, str) or not query.strip()
            for query in self.search_history
        ):
            raise ValueError("every search history query must be a non-empty string.")

        if not isinstance(self.seen_evidence_ids, frozenset):
            raise TypeError("seen_evidence_ids must be a frozenset of strings.")
        if any(
            not isinstance(evidence_id, str) or not evidence_id.strip()
            for evidence_id in self.seen_evidence_ids
        ):
            raise ValueError("every seen evidence ID must be a non-empty string.")

        if not isinstance(self.cited_evidence, tuple):
            raise TypeError("cited_evidence must be a tuple of strings.")
        if any(
            not isinstance(evidence_id, str) or not evidence_id.strip()
            for evidence_id in self.cited_evidence
        ):
            raise ValueError("every cited evidence ID must be a non-empty string.")
        if len(set(self.cited_evidence)) != len(self.cited_evidence):
            raise ValueError("cited_evidence must not contain duplicates.")
        if not set(self.cited_evidence).issubset(self.seen_evidence_ids):
            raise ValueError("cited_evidence must have been seen in this episode.")

        if self.termination_reason is not None and not isinstance(
            self.termination_reason,
            TerminationReason,
        ):
            raise TypeError("termination_reason must be a TerminationReason.")

        if self.termination_reason == TerminationReason.ANSWERED:
            if not isinstance(self.final_answer, str) or not self.final_answer.strip():
                raise ValueError("answered episode must contain a final answer.")
            object.__setattr__(self, "final_answer", self.final_answer.strip())
        elif self.final_answer is not None or self.cited_evidence:
            raise ValueError(
                "final answer and cited evidence require ANSWERED termination."
            )

    @classmethod
    def start(cls, question: str, max_search_calls: int) -> "EpisodeState":
        """创建尚未执行任何动作的初始Episode状态。"""
        return cls(question=question, max_search_calls=max_search_calls)

    @property
    def remaining_search_budget(self) -> int:
        """返回还能合法执行多少次Search。"""
        return self.max_search_calls - self.search_calls_used

    @property
    def is_terminated(self) -> bool:
        """表示Episode是否已经结束。"""
        return self.termination_reason is not None

    @property
    def can_search(self) -> bool:
        """只有未终止且仍有搜索预算时才能执行Search。"""
        return not self.is_terminated and self.remaining_search_budget > 0
