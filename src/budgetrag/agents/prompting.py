"""把当前Trajectory渲染为Qwen可接收的Agent消息。"""

from typing import Literal, TypedDict

from budgetrag.environment.loop import StepOutcome
from budgetrag.trajectories.schema import Trajectory


class ChatMessage(TypedDict):
    """Hugging Face Chat Template使用的一条角色消息。"""

    role: Literal["system", "user"]
    content: str


AGENT_SYSTEM_PROMPT = """You are a retrieval agent that answers questions with verifiable evidence.

Return exactly one JSON object and no markdown, explanation, or extra text.

Allowed actions:
1. Search when the currently visible evidence is insufficient and search budget remains:
{"action":"search","query":"a focused search query"}
2. Answer when the evidence is sufficient or no search budget remains:
{"action":"answer","answer":"the final answer","evidence":["visible sentence evidence ID"]}

Rules:
- Use only one of the two JSON schemas above and include every required field.
- Make each search query focused on the missing information.
- Answer as soon as the available evidence is sufficient; do not search unnecessarily.
- Cite only exact IDs shown after evidence_id= in Retrieved evidence.
- Copy the complete evidence_id, including its :sent:<number> suffix.
- Document titles are context, not evidence IDs; never cite a title.
- The evidence array may be empty when no retrieved evidence is needed or available.
- If Remaining search budget is 0, you must use the answer action.
"""


def _render_search_history(trajectory: Trajectory) -> str:
    """按执行顺序展示历史Query，让模型识别重复搜索和Query演进。"""
    history = trajectory.current_state.search_history
    if not history:
        return "(none)"
    return "\n".join(
        f"{index}. {query}"
        for index, query in enumerate(history, start=1)
    )


def _render_retrieved_evidence(trajectory: Trajectory) -> str:
    """展示标题、可引用句子ID和原文，不展示不可引用的文档ID。"""
    sections: list[str] = []
    search_number = 0
    for step in trajectory.steps:
        if step.outcome != StepOutcome.SEARCHED or step.observation is None:
            # 非终止Trajectory按Schema只可能包含成功Search；显式检查可避免
            # 未来扩展Outcome时把不完整Step悄悄渲染进模型输入。
            raise ValueError(
                "active trajectory must contain only complete SEARCHED steps."
            )

        search_number += 1
        observation = step.observation
        section_lines = [
            f"Search {search_number} query: {observation.query}",
        ]
        if not observation.documents:
            section_lines.append("(no documents retrieved)")
        for document in observation.documents:
            section_lines.append(
                f'Document {document.rank}: title="{document.title}"'
            )
            section_lines.extend(
                f"- evidence_id={sentence.evidence_id} | text={sentence.text}"
                for sentence in document.sentences
            )
        sections.append("\n".join(section_lines))

    return "\n\n".join(sections) if sections else "(none)"


def render_agent_messages(trajectory: Trajectory) -> list[ChatMessage]:
    """根据当前未终止Trajectory生成确定性的System/User消息。

    System消息固定工具协议和行为边界；User消息只包含当前问题、预算、历史
    Query及Trajectory中真实出现过的Observation。Gold Answer和Supporting
    Facts不属于函数输入，因此不会泄漏给模型。
    """
    if not isinstance(trajectory, Trajectory):
        raise TypeError("trajectory must be a Trajectory.")
    if trajectory.is_terminated:
        raise ValueError("cannot render a prompt for a terminated trajectory.")

    state = trajectory.current_state
    user_prompt = f"""Question:
{state.question}

Current state:
- Current step: {state.current_step}
- Search calls used: {state.search_calls_used}
- Remaining search budget: {state.remaining_search_budget}

Search history:
{_render_search_history(trajectory)}

Retrieved evidence:
{_render_retrieved_evidence(trajectory)}

Choose the next action."""
    return [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
