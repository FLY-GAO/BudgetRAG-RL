"""Search/Answer 动作的可信内部表示与确定性序列化。"""

import json
from dataclasses import dataclass, field
from typing import Literal, TypeAlias


def _normalize_non_empty_text(value: object, field_name: str) -> str:
    """验证并清理 Query、Answer 等必须非空的文本字段。"""
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string.")
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} must not be empty.")
    return normalized


@dataclass(frozen=True, slots=True)
class SearchAction:
    """Parser 验证成功后交给 Environment 的搜索动作。

    ``action`` 不是构造参数，而是固定为 ``search``，因此程序内部不会生成
    动作名称与数据类型互相矛盾的对象。Query 只清理两端空白，不擅自改写
    Agent 选择的关键词。
    """

    query: str
    action: Literal["search"] = field(default="search", init=False)

    def __post_init__(self) -> None:
        normalized_query = _normalize_non_empty_text(self.query, "query")
        # frozen dataclass 禁止普通赋值；初始化校验阶段需用 object.__setattr__。
        object.__setattr__(self, "query", normalized_query)

    def to_payload(self) -> dict[str, object]:
        """返回符合外部 JSON 协议的普通字典。"""
        return {"action": self.action, "query": self.query}


@dataclass(frozen=True, slots=True)
class AnswerAction:
    """Parser 验证成功后交给 Environment 的最终回答动作。

    Evidence 在内部使用 tuple，避免动作创建后被意外修改；序列化时再转换成
    JSON 数组对应的 list。空 Evidence 合法，用于保留无检索回答和
    Under-search 行为；ID 是否真实且已被观察，由后续 Environment 检查。
    """

    answer: str
    evidence: tuple[str, ...]
    action: Literal["answer"] = field(default="answer", init=False)

    def __post_init__(self) -> None:
        normalized_answer = _normalize_non_empty_text(self.answer, "answer")
        object.__setattr__(self, "answer", normalized_answer)

        if not isinstance(self.evidence, tuple):
            raise TypeError("evidence must be a tuple of strings.")
        for evidence_id in self.evidence:
            if not isinstance(evidence_id, str):
                raise TypeError("every evidence ID must be a string.")
            if not evidence_id.strip():
                raise ValueError("every evidence ID must not be empty.")

    def to_payload(self) -> dict[str, object]:
        """返回符合外部 JSON 协议的普通字典。"""
        return {
            "action": self.action,
            "answer": self.answer,
            "evidence": list(self.evidence),
        }


AgentAction: TypeAlias = SearchAction | AnswerAction


def serialize_action(action: AgentAction) -> str:
    """把可信动作序列化为紧凑、字段顺序稳定的 JSON 字符串。"""
    if not isinstance(action, (SearchAction, AnswerAction)):
        raise TypeError("action must be a SearchAction or AnswerAction.")
    return json.dumps(
        action.to_payload(),
        ensure_ascii=False,
        separators=(",", ":"),
    )
