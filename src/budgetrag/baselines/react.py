"""复用统一Agent Loop实现Prompt/ReAct动态检索Baseline。"""

from collections.abc import Sequence
from dataclasses import dataclass

from budgetrag.agents.qwen import DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION
from budgetrag.agents.runner import (
    AgentGenerator,
    AgentLoopResult,
    AgentLoopStopReason,
    run_agent_loop,
)
from budgetrag.environment.episode import EpisodeState, TerminationReason
from budgetrag.environment.loop import StepOutcome
from budgetrag.evaluation.answer_metrics import normalize_answer
from budgetrag.retrieval.bm25 import BM25Index
from budgetrag.retrieval.corpus import DocumentRecord
from budgetrag.trajectories.schema import Trajectory


REACT_PROMPT_VERSION = "react_agent_v1"
REACT_RESULT_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class ReActConfig:
    """固定影响ReAct公平比较的模型、检索预算和Runner保护参数。

    ``max_search_calls``限制真正发生的Retriever调用；``max_steps``限制模型
    最多输出多少个Action。后者至少比搜索预算多一步，保证Agent用完全部搜索
    预算后仍有机会输出最终Answer，而不是被Runner提前截停。
    """

    top_k: int = 5
    max_search_calls: int = 3
    max_steps: int = 4
    max_new_tokens: int = 128
    model_id: str = DEFAULT_MODEL_ID
    model_revision: str = DEFAULT_MODEL_REVISION
    prompt_version: str = REACT_PROMPT_VERSION

    def __post_init__(self) -> None:
        for field_name, value in (
            ("top_k", self.top_k),
            ("max_search_calls", self.max_search_calls),
            ("max_steps", self.max_steps),
            ("max_new_tokens", self.max_new_tokens),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an integer.")
        if self.top_k <= 0:
            raise ValueError("top_k must be positive.")
        if self.max_search_calls < 0:
            raise ValueError("max_search_calls must not be negative.")
        if self.max_steps <= self.max_search_calls:
            raise ValueError(
                "max_steps must leave one step to answer after the full search budget."
            )
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive.")

        for field_name, value in (
            ("model_id", self.model_id),
            ("model_revision", self.model_revision),
            ("prompt_version", self.prompt_version),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string.")
            object.__setattr__(self, field_name, value.strip())

    def to_payload(self) -> dict[str, object]:
        """生成后续实验配置和结果文件共用的稳定配置对象。"""
        return {
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "prompt_version": self.prompt_version,
            "max_new_tokens": self.max_new_tokens,
            "agent": {
                "max_steps": self.max_steps,
                "max_search_calls": self.max_search_calls,
            },
            "retriever": {
                "name": "bm25",
                "query_strategy": "model_generated_dynamic",
                "top_k": self.top_k,
            },
        }


@dataclass(frozen=True, slots=True)
class ReActResult:
    """保存统一Loop结果，并从真实Trajectory派生行为和成本诊断。"""

    loop: AgentLoopResult
    config: ReActConfig

    def __post_init__(self) -> None:
        if not isinstance(self.loop, AgentLoopResult):
            raise TypeError("loop must be an AgentLoopResult.")
        if not isinstance(self.config, ReActConfig):
            raise TypeError("config must be a ReActConfig.")

        trajectory = self.loop.trajectory
        if trajectory.top_k != self.config.top_k:
            raise ValueError("trajectory top_k does not match ReAct config.")
        if (
            trajectory.initial_state.max_search_calls
            != self.config.max_search_calls
        ):
            raise ValueError("trajectory search budget does not match ReAct config.")
        if self.loop.max_steps != self.config.max_steps:
            raise ValueError("loop max_steps does not match ReAct config.")
        if self.loop.max_new_tokens != self.config.max_new_tokens:
            raise ValueError("loop max_new_tokens does not match ReAct config.")
        for generation, step in zip(
            self.loop.generations,
            trajectory.steps,
            strict=True,
        ):
            if generation.raw_text != step.raw_text:
                raise ValueError(
                    "generation raw_text does not match its trajectory step."
                )

    @property
    def sample_id(self) -> str:
        return self.loop.trajectory.sample_id

    @property
    def question(self) -> str:
        return self.loop.trajectory.initial_state.question

    @property
    def action_count(self) -> int:
        """模型实际输出的Action数；每个Action对应一次生成调用。"""
        return len(self.loop.trajectory.steps)

    @property
    def search_call_count(self) -> int:
        """只统计成功进入Retriever的Search，不把超预算请求算成调用。"""
        return self.loop.trajectory.current_state.search_calls_used

    @property
    def predicted_answer(self) -> str | None:
        return self.loop.trajectory.current_state.final_answer

    @property
    def normalized_answer(self) -> str | None:
        """使用项目统一Answer规则规范化有效预测；失败结果保持None。"""
        return (
            normalize_answer(self.predicted_answer)
            if self.predicted_answer is not None
            else None
        )

    @property
    def cited_evidence(self) -> tuple[str, ...]:
        return self.loop.trajectory.current_state.cited_evidence

    @property
    def termination_reason(self) -> TerminationReason | None:
        return self.loop.trajectory.current_state.termination_reason

    @property
    def is_valid_prediction(self) -> bool:
        return self.termination_reason == TerminationReason.ANSWERED

    @property
    def failure_code(self) -> str | None:
        """区分Parser/Environment失败与Runner达到步骤上限。"""
        if self.is_valid_prediction:
            return None
        if self.loop.stop_reason == AgentLoopStopReason.MAX_STEPS_REACHED:
            return self.loop.stop_reason.value
        final_step = self.loop.trajectory.steps[-1]
        if final_step.error_code is not None:
            return final_step.error_code
        return (
            self.termination_reason.value
            if self.termination_reason is not None
            else None
        )

    @property
    def duplicate_query_count(self) -> int:
        """统计成功Search历史中的精确重复Query次数，不擅自改写模型行为。"""
        history = self.loop.trajectory.current_state.search_history
        return len(history) - len(set(history))

    @property
    def retrieved_document_count(self) -> int:
        return sum(
            len(step.observation.documents)
            for step in self.loop.trajectory.steps
            if step.outcome == StepOutcome.SEARCHED
            and step.observation is not None
        )

    @property
    def unique_document_count(self) -> int:
        return len(
            {
                document.doc_id
                for step in self.loop.trajectory.steps
                if step.outcome == StepOutcome.SEARCHED
                and step.observation is not None
                for document in step.observation.documents
            }
        )

    @property
    def duplicate_document_count(self) -> int:
        return self.retrieved_document_count - self.unique_document_count

    @property
    def total_input_tokens(self) -> int:
        return self.loop.total_input_tokens

    @property
    def total_generated_tokens(self) -> int:
        return self.loop.total_generated_tokens

    @property
    def total_tokens(self) -> int:
        return self.loop.total_tokens

    def to_payload(self) -> dict[str, object]:
        """生成不含Gold的版本化单样本结果，供后续严格持久化。

        Trajectory和逐步Token是原始事实；Behavior、Termination和总Token是
        便于分析的冗余字段。后续从不可信JSON恢复时必须重建领域对象并重新
        计算这些冗余值，不能只检查字段存在。
        """
        token_steps = [
            {
                "step_index": step_index,
                "input": generation.input_token_count,
                "generated": generation.generated_token_count,
                "total": (
                    generation.input_token_count
                    + generation.generated_token_count
                ),
            }
            for step_index, generation in enumerate(
                self.loop.generations,
                start=1,
            )
        ]
        return {
            "schema_version": REACT_RESULT_SCHEMA_VERSION,
            "method": "react_agent",
            "sample_id": self.sample_id,
            "question": self.question,
            "config": self.config.to_payload(),
            "trajectory": self.loop.trajectory.to_payload(),
            "prediction": {
                "answer": self.predicted_answer,
                "normalized_answer": self.normalized_answer,
                "cited_evidence": list(self.cited_evidence),
            },
            "termination": {
                "is_valid_prediction": self.is_valid_prediction,
                "runner_stop_reason": self.loop.stop_reason.value,
                "environment_reason": (
                    self.termination_reason.value
                    if self.termination_reason is not None
                    else None
                ),
                "failure_code": self.failure_code,
            },
            "behavior": {
                "action_count": self.action_count,
                "search_calls": self.search_call_count,
                "duplicate_queries": self.duplicate_query_count,
                "retrieved_documents": self.retrieved_document_count,
                "unique_documents": self.unique_document_count,
                "duplicate_documents": self.duplicate_document_count,
            },
            "token_usage": {
                "steps": token_steps,
                "input": self.total_input_tokens,
                "generated": self.total_generated_tokens,
                "total": self.total_tokens,
            },
        }


def run_react(
    sample_id: str,
    question: str,
    documents: Sequence[DocumentRecord],
    generator: AgentGenerator,
    *,
    config: ReActConfig | None = None,
) -> ReActResult:
    """为一道题创建干净Episode，并完全复用统一Agent Loop运行ReAct。"""
    if config is None:
        config = ReActConfig()
    if not isinstance(config, ReActConfig):
        raise TypeError("config must be a ReActConfig.")

    index = BM25Index(documents)
    trajectory = Trajectory(
        sample_id=sample_id,
        top_k=config.top_k,
        initial_state=EpisodeState.start(question, config.max_search_calls),
    )
    loop = run_agent_loop(
        trajectory,
        index,
        generator,
        max_steps=config.max_steps,
        max_new_tokens=config.max_new_tokens,
    )
    return ReActResult(loop=loop, config=config)
