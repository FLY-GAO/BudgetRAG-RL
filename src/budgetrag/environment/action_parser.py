"""把不可信的模型文本解析为可信的Search/Answer动作。"""

import json
from dataclasses import dataclass
from enum import StrEnum

from budgetrag.environment.actions import (
    AgentAction,
    AnswerAction,
    SearchAction,
)


class ActionParseErrorCode(StrEnum):
    """稳定的解析错误类别，供轨迹统计和Invalid Action Reward使用。"""

    INVALID_JSON = "invalid_json"
    DUPLICATE_KEY = "duplicate_key"
    TOP_LEVEL_NOT_OBJECT = "top_level_not_object"
    MISSING_ACTION = "missing_action"
    INVALID_ACTION_TYPE = "invalid_action_type"
    UNKNOWN_ACTION = "unknown_action"
    MISSING_FIELD = "missing_field"
    EXTRA_FIELD = "extra_field"
    INVALID_FIELD_TYPE = "invalid_field_type"
    EMPTY_FIELD = "empty_field"


@dataclass(frozen=True, slots=True)
class ActionParseError:
    """一次预期内的模型输出错误，而不是让程序退出的Python异常。"""

    code: ActionParseErrorCode
    message: str


@dataclass(frozen=True, slots=True)
class ActionParseResult:
    """解析结果：成功动作和错误信息必须有且只有一个。"""

    action: AgentAction | None = None
    error: ActionParseError | None = None

    def __post_init__(self) -> None:
        if (self.action is None) == (self.error is None):
            raise ValueError("exactly one of action or error must be provided.")

    @property
    def is_valid(self) -> bool:
        """表示原始文本是否成功解析为可信动作。"""
        return self.action is not None


class _DuplicateKeyError(ValueError):
    """在json.loads回调中标记重复字段，便于单独分类。"""


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """构造JSON对象，同时拒绝默认解析器会静默覆盖的重复字段。"""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _reject_non_standard_constant(value: str) -> None:
    """拒绝NaN和Infinity等不属于标准JSON的Python扩展值。"""
    raise ValueError(f"non-standard JSON constant: {value}")


def _failure(code: ActionParseErrorCode, message: str) -> ActionParseResult:
    """构造统一的失败结果，避免各分支遗漏错误结构。"""
    return ActionParseResult(error=ActionParseError(code, message))


def _validate_exact_fields(
    payload: dict[str, object],
    expected_fields: set[str],
) -> ActionParseResult | None:
    """检查必需字段和多余字段；没有问题时返回None。"""
    actual_fields = set(payload)
    missing_fields = sorted(expected_fields - actual_fields)
    if missing_fields:
        return _failure(
            ActionParseErrorCode.MISSING_FIELD,
            f"missing required fields: {', '.join(missing_fields)}",
        )

    extra_fields = sorted(actual_fields - expected_fields)
    if extra_fields:
        return _failure(
            ActionParseErrorCode.EXTRA_FIELD,
            f"unexpected fields: {', '.join(extra_fields)}",
        )
    return None


def parse_action(raw_text: str) -> ActionParseResult:
    """严格解析一段模型文本，不从Markdown或其他说明中猜测JSON。

    模型产生的非法输出是Agent运行中的预期事件，因此本函数把它们转换成
    稳定错误码，而不是让异常逃逸并中断整批Rollout。非字符串输入属于调用
    方编程错误，仍抛出TypeError以尽早暴露。
    """
    if not isinstance(raw_text, str):
        raise TypeError("raw_text must be a string.")

    try:
        payload = json.loads(
            raw_text,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_non_standard_constant,
        )
    except _DuplicateKeyError as error:
        return _failure(ActionParseErrorCode.DUPLICATE_KEY, str(error))
    except (json.JSONDecodeError, ValueError) as error:
        return _failure(ActionParseErrorCode.INVALID_JSON, str(error))

    if not isinstance(payload, dict):
        return _failure(
            ActionParseErrorCode.TOP_LEVEL_NOT_OBJECT,
            "top-level JSON value must be an object.",
        )

    if "action" not in payload:
        return _failure(
            ActionParseErrorCode.MISSING_ACTION,
            "required field 'action' is missing.",
        )

    action_name = payload["action"]
    if not isinstance(action_name, str):
        return _failure(
            ActionParseErrorCode.INVALID_ACTION_TYPE,
            "field 'action' must be a string.",
        )
    if action_name not in {"search", "answer"}:
        return _failure(
            ActionParseErrorCode.UNKNOWN_ACTION,
            f"unknown action: {action_name}",
        )

    if action_name == "search":
        field_error = _validate_exact_fields(payload, {"action", "query"})
        if field_error is not None:
            return field_error

        query = payload["query"]
        if not isinstance(query, str):
            return _failure(
                ActionParseErrorCode.INVALID_FIELD_TYPE,
                "field 'query' must be a string.",
            )
        if not query.strip():
            return _failure(
                ActionParseErrorCode.EMPTY_FIELD,
                "field 'query' must not be empty.",
            )
        return ActionParseResult(action=SearchAction(query))

    field_error = _validate_exact_fields(
        payload,
        {"action", "answer", "evidence"},
    )
    if field_error is not None:
        return field_error

    answer = payload["answer"]
    if not isinstance(answer, str):
        return _failure(
            ActionParseErrorCode.INVALID_FIELD_TYPE,
            "field 'answer' must be a string.",
        )
    if not answer.strip():
        return _failure(
            ActionParseErrorCode.EMPTY_FIELD,
            "field 'answer' must not be empty.",
        )

    evidence = payload["evidence"]
    if not isinstance(evidence, list):
        return _failure(
            ActionParseErrorCode.INVALID_FIELD_TYPE,
            "field 'evidence' must be an array.",
        )
    for index, evidence_id in enumerate(evidence):
        if not isinstance(evidence_id, str):
            return _failure(
                ActionParseErrorCode.INVALID_FIELD_TYPE,
                f"evidence[{index}] must be a string.",
            )
        if not evidence_id.strip():
            return _failure(
                ActionParseErrorCode.EMPTY_FIELD,
                f"evidence[{index}] must not be empty.",
            )

    return ActionParseResult(action=AnswerAction(answer, tuple(evidence)))
