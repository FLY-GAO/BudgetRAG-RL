"""把完整Canonical SFT轨迹展开成逐步决策监督样本。"""

from dataclasses import dataclass, field
from typing import Literal, TypedDict

from budgetrag.agents.prompting import ChatMessage, render_agent_messages
from budgetrag.environment.actions import AgentAction, serialize_action
from budgetrag.training.sft_schema import CanonicalSFTTrajectory, SFTSource
from budgetrag.trajectories.schema import Trajectory


SFT_EXAMPLE_SCHEMA_VERSION = 1
SFT_EXAMPLE_ID_PREFIX = "sftex:v1:"


class AssistantTarget(TypedDict):
    """一个Decision Example要求模型生成的Assistant消息。"""

    role: Literal["assistant"]
    content: str


@dataclass(frozen=True, slots=True)
class SFTDecisionExample:
    """完整轨迹中某一个决策位置的临时监督样本。

    ``step_number``从1开始。例如第2步样本的输入前缀只含第1步，目标则是
    完整轨迹中的第2个Action。对象只保存父轨迹和位置，Prompt与目标文本
    每次都通过现有推理组件派生，避免在磁盘中保存第二份可能过期的事实。
    """

    canonical_trajectory: CanonicalSFTTrajectory
    step_number: int
    schema_version: int = field(
        default=SFT_EXAMPLE_SCHEMA_VERSION,
        init=False,
    )
    example_id: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.canonical_trajectory, CanonicalSFTTrajectory):
            raise TypeError(
                "canonical_trajectory must be a CanonicalSFTTrajectory."
            )
        if isinstance(self.step_number, bool) or not isinstance(
            self.step_number,
            int,
        ):
            raise TypeError("step_number must be an integer.")
        if not 1 <= self.step_number <= len(
            self.canonical_trajectory.trajectory.steps
        ):
            raise ValueError("step_number is outside the parent trajectory.")

        object.__setattr__(
            self,
            "example_id",
            f"{SFT_EXAMPLE_ID_PREFIX}"
            f"{self.canonical_trajectory.trajectory_id}:"
            f"step:{self.step_number}",
        )

    @property
    def source(self) -> SFTSource:
        """继承父轨迹来源，保证同题的所有步骤属于同一Split。"""
        return self.canonical_trajectory.source

    @property
    def trajectory_prefix(self) -> Trajectory:
        """返回目标Action发生前的合法轨迹，不包含目标步本身。"""
        complete = self.canonical_trajectory.trajectory
        return Trajectory(
            sample_id=complete.sample_id,
            top_k=complete.top_k,
            initial_state=complete.initial_state,
            steps=complete.steps[: self.step_number - 1],
        )

    @property
    def action(self) -> AgentAction:
        """返回当前位置需要学习的可信Action对象。"""
        step = self.canonical_trajectory.trajectory.steps[self.step_number - 1]
        assert step.action is not None
        return step.action

    @property
    def messages(self) -> list[ChatMessage]:
        """复用推理时Prompt Renderer生成当前状态的System/User消息。"""
        return render_agent_messages(self.trajectory_prefix)

    @property
    def target_action(self) -> AssistantTarget:
        """复用严格Serializer生成唯一的Assistant监督目标。"""
        return {
            "role": "assistant",
            "content": serialize_action(self.action),
        }


def expand_sft_decision_examples(
    canonical_trajectory: CanonicalSFTTrajectory,
) -> tuple[SFTDecisionExample, ...]:
    """按动作顺序把一条完整轨迹展开为确定性的逐步监督样本。

    一条含N个Action的轨迹恰好产生N个样本；第N个样本只看前N-1步。
    返回tuple是为了避免调用方意外改变顺序或增删样本。
    """
    if not isinstance(canonical_trajectory, CanonicalSFTTrajectory):
        raise TypeError(
            "canonical_trajectory must be a CanonicalSFTTrajectory."
        )
    return tuple(
        SFTDecisionExample(canonical_trajectory, step_number)
        for step_number in range(
            1,
            len(canonical_trajectory.trajectory.steps) + 1,
        )
    )
