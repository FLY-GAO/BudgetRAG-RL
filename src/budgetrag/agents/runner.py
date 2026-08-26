"""驱动模型与Environment反复交互，形成一条完整Agent Trajectory。"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from budgetrag.agents.prompting import ChatMessage, render_agent_messages
from budgetrag.agents.qwen import GenerationResult
from budgetrag.environment.loop import step_from_text
from budgetrag.retrieval.bm25 import BM25Index
from budgetrag.trajectories.schema import Trajectory


class AgentGenerator(Protocol):
    """Runner所需的最小生成接口，真实Qwen和测试Fake都可以实现。"""

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_new_tokens: int,
    ) -> GenerationResult:
        """根据当前消息生成一条未经修补的Action文本。"""
        ...


class AgentLoopStopReason(StrEnum):
    """区分Environment正常结束与Runner保护性截停。"""

    ENVIRONMENT_TERMINATED = "environment_terminated"
    MAX_STEPS_REACHED = "max_steps_reached"


@dataclass(frozen=True, slots=True)
class AgentLoopResult:
    """保存完整Trajectory、逐步生成成本和Runner停止原因。"""

    trajectory: Trajectory
    generations: tuple[GenerationResult, ...]
    max_steps: int
    max_new_tokens: int
    stop_reason: AgentLoopStopReason

    def __post_init__(self) -> None:
        if not isinstance(self.trajectory, Trajectory):
            raise TypeError("trajectory must be a Trajectory.")
        if not isinstance(self.generations, tuple) or any(
            not isinstance(generation, GenerationResult)
            for generation in self.generations
        ):
            raise TypeError("generations must be a tuple of GenerationResult.")
        for field_name, value in (
            ("max_steps", self.max_steps),
            ("max_new_tokens", self.max_new_tokens),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{field_name} must be positive.")
        if not isinstance(self.stop_reason, AgentLoopStopReason):
            raise TypeError("stop_reason must be an AgentLoopStopReason.")
        if len(self.generations) != len(self.trajectory.steps):
            raise ValueError("every trajectory step must have one generation record.")

        if self.stop_reason == AgentLoopStopReason.ENVIRONMENT_TERMINATED:
            if not self.trajectory.is_terminated:
                raise ValueError(
                    "environment termination requires a terminated trajectory."
                )
        elif self.trajectory.is_terminated or len(self.trajectory.steps) != self.max_steps:
            raise ValueError(
                "step-limit termination requires an active trajectory at max_steps."
            )

    @property
    def total_input_tokens(self) -> int:
        """累计每一步重新编码完整Prompt所消耗的输入Token。"""
        return sum(
            generation.input_token_count for generation in self.generations
        )

    @property
    def total_generated_tokens(self) -> int:
        """累计模型在全部步骤中生成的Token。"""
        return sum(
            generation.generated_token_count for generation in self.generations
        )

    @property
    def total_tokens(self) -> int:
        """返回输入与生成Token之和，供后续成本指标使用。"""
        return self.total_input_tokens + self.total_generated_tokens


def run_agent_loop(
    trajectory: Trajectory,
    index: BM25Index,
    generator: AgentGenerator,
    *,
    max_steps: int,
    max_new_tokens: int,
) -> AgentLoopResult:
    """从干净初始Trajectory运行，直到Environment结束或达到步骤上限。

    每一步都从更新后的Trajectory重新渲染Prompt，因此后续Action能够看到
    之前的Query和Observation。模型输出不会在Runner中修补，而是原样交给
    M3 Parser/Environment；模型格式错误属于可记录的Agent结果，模型加载或
    生成异常则继续向上抛出，避免把基础设施故障误记为Agent行为。
    """
    if not isinstance(trajectory, Trajectory):
        raise TypeError("trajectory must be a Trajectory.")
    if trajectory.steps or trajectory.is_terminated:
        raise ValueError("run_agent_loop requires a clean initial trajectory.")
    if not isinstance(index, BM25Index):
        raise TypeError("index must be a BM25Index.")
    for field_name, value in (
        ("max_steps", max_steps),
        ("max_new_tokens", max_new_tokens),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{field_name} must be an integer.")
        if value <= 0:
            raise ValueError(f"{field_name} must be positive.")

    current_trajectory = trajectory
    generations: list[GenerationResult] = []
    while not current_trajectory.is_terminated and len(generations) < max_steps:
        messages = render_agent_messages(current_trajectory)
        generation = generator.generate(
            messages,
            max_new_tokens=max_new_tokens,
        )
        if not isinstance(generation, GenerationResult):
            raise TypeError("generator.generate must return GenerationResult.")

        step = step_from_text(
            current_trajectory.current_state,
            generation.raw_text,
            index,
            top_k=current_trajectory.top_k,
        )
        current_trajectory = current_trajectory.append(step)
        generations.append(generation)

    stop_reason = (
        AgentLoopStopReason.ENVIRONMENT_TERMINATED
        if current_trajectory.is_terminated
        else AgentLoopStopReason.MAX_STEPS_REACHED
    )
    return AgentLoopResult(
        trajectory=current_trajectory,
        generations=tuple(generations),
        max_steps=max_steps,
        max_new_tokens=max_new_tokens,
        stop_reason=stop_reason,
    )
