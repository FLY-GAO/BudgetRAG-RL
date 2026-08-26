"""把不可信的Trajectory Payload严格重建为项目内部对象。"""

import json

from budgetrag.environment.action_parser import parse_action
from budgetrag.environment.actions import AgentAction, AnswerAction, SearchAction
from budgetrag.environment.episode import EpisodeState, TerminationReason
from budgetrag.environment.loop import AgentStepResult, StepOutcome
from budgetrag.environment.observation import (
    ObservedDocument,
    ObservedSentence,
    SearchObservation,
)
from budgetrag.trajectories.schema import TRAJECTORY_SCHEMA_VERSION, Trajectory


def _require_object(value: object, location: str) -> dict[str, object]:
    """要求当前位置是JSON对象，避免后续出现含义不清的索引异常。"""
    if not isinstance(value, dict):
        raise ValueError(f"{location} must be an object.")
    if any(not isinstance(key, str) for key in value):
        raise ValueError(f"{location} must only contain string keys.")
    return value


def _require_exact_fields(
    payload: dict[str, object],
    expected_fields: set[str],
    location: str,
) -> None:
    """拒绝缺失或未知字段，防止版本不一致时静默丢失数据。"""
    actual_fields = set(payload)
    missing_fields = sorted(expected_fields - actual_fields)
    if missing_fields:
        raise ValueError(
            f"{location} is missing fields: {', '.join(missing_fields)}."
        )
    extra_fields = sorted(actual_fields - expected_fields)
    if extra_fields:
        raise ValueError(
            f"{location} has unexpected fields: {', '.join(extra_fields)}."
        )


def _require_int(value: object, location: str) -> int:
    """读取真正的整数；JSON布尔值在Python中也是int子类，需显式拒绝。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{location} must be an integer.")
    return value


def _require_number(value: object, location: str) -> int | float:
    """读取JSON数值，并把有限性等领域约束留给Observation对象验证。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{location} must be a number.")
    return value


def _require_string(value: object, location: str) -> str:
    """读取字符串；能否为空由对应领域对象或调用位置继续判断。"""
    if not isinstance(value, str):
        raise ValueError(f"{location} must be a string.")
    return value


def _require_list(value: object, location: str) -> list[object]:
    """要求JSON数组，不能把tuple等Python对象冒充磁盘中的JSON数据。"""
    if not isinstance(value, list):
        raise ValueError(f"{location} must be an array.")
    return value


def _string_tuple(value: object, location: str) -> tuple[str, ...]:
    """把JSON字符串数组转换为不可变tuple，同时保留原有顺序。"""
    items = _require_list(value, location)
    return tuple(
        _require_string(item, f"{location}[{index}]")
        for index, item in enumerate(items)
    )


def _state_from_payload(value: object, location: str) -> EpisodeState:
    """重建EpisodeState，并验证保存值与派生预算完全一致。"""
    payload = _require_object(value, location)
    _require_exact_fields(
        payload,
        {
            "question",
            "max_search_calls",
            "search_calls_used",
            "remaining_search_budget",
            "current_step",
            "search_history",
            "seen_evidence_ids",
            "final_answer",
            "cited_evidence",
            "termination_reason",
        },
        location,
    )

    seen_evidence = _string_tuple(
        payload["seen_evidence_ids"],
        f"{location}.seen_evidence_ids",
    )
    # frozenset会自动去重，因此转换前先拒绝重复，不能悄悄修复损坏文件。
    if len(seen_evidence) != len(set(seen_evidence)):
        raise ValueError(f"{location}.seen_evidence_ids contains duplicates.")

    termination_value = payload["termination_reason"]
    if termination_value is None:
        termination_reason = None
    else:
        termination_text = _require_string(
            termination_value,
            f"{location}.termination_reason",
        )
        try:
            termination_reason = TerminationReason(termination_text)
        except ValueError as error:
            raise ValueError(
                f"{location}.termination_reason is unknown: {termination_text}."
            ) from error

    final_answer_value = payload["final_answer"]
    final_answer = (
        None
        if final_answer_value is None
        else _require_string(final_answer_value, f"{location}.final_answer")
    )
    state = EpisodeState(
        question=_require_string(payload["question"], f"{location}.question"),
        max_search_calls=_require_int(
            payload["max_search_calls"],
            f"{location}.max_search_calls",
        ),
        search_calls_used=_require_int(
            payload["search_calls_used"],
            f"{location}.search_calls_used",
        ),
        current_step=_require_int(
            payload["current_step"],
            f"{location}.current_step",
        ),
        search_history=_string_tuple(
            payload["search_history"],
            f"{location}.search_history",
        ),
        seen_evidence_ids=frozenset(seen_evidence),
        final_answer=final_answer,
        cited_evidence=_string_tuple(
            payload["cited_evidence"],
            f"{location}.cited_evidence",
        ),
        termination_reason=termination_reason,
    )

    stored_remaining_budget = _require_int(
        payload["remaining_search_budget"],
        f"{location}.remaining_search_budget",
    )
    if stored_remaining_budget != state.remaining_search_budget:
        raise ValueError(f"{location}.remaining_search_budget is inconsistent.")
    return state


def _sentence_from_payload(value: object, location: str) -> ObservedSentence:
    """重建Agent实际看见的一条句子。"""
    payload = _require_object(value, location)
    _require_exact_fields(payload, {"sent_id", "evidence_id", "text"}, location)
    return ObservedSentence(
        sent_id=_require_int(payload["sent_id"], f"{location}.sent_id"),
        evidence_id=_require_string(
            payload["evidence_id"],
            f"{location}.evidence_id",
        ),
        text=_require_string(payload["text"], f"{location}.text"),
    )


def _document_from_payload(value: object, location: str) -> ObservedDocument:
    """重建一次检索结果中的一篇有排名段落。"""
    payload = _require_object(value, location)
    _require_exact_fields(
        payload,
        {"rank", "score", "doc_id", "title", "sentences"},
        location,
    )
    sentence_values = _require_list(
        payload["sentences"],
        f"{location}.sentences",
    )
    return ObservedDocument(
        rank=_require_int(payload["rank"], f"{location}.rank"),
        score=_require_number(payload["score"], f"{location}.score"),
        doc_id=_require_string(payload["doc_id"], f"{location}.doc_id"),
        title=_require_string(payload["title"], f"{location}.title"),
        sentences=tuple(
            _sentence_from_payload(sentence, f"{location}.sentences[{index}]")
            for index, sentence in enumerate(sentence_values)
        ),
    )


def _observation_from_payload(value: object, location: str) -> SearchObservation:
    """逐层重建SearchObservation，让排名和Evidence约束再次执行。"""
    payload = _require_object(value, location)
    _require_exact_fields(payload, {"query", "documents"}, location)
    document_values = _require_list(
        payload["documents"],
        f"{location}.documents",
    )
    return SearchObservation(
        query=_require_string(payload["query"], f"{location}.query"),
        documents=tuple(
            _document_from_payload(document, f"{location}.documents[{index}]")
            for index, document in enumerate(document_values)
        ),
    )


def _action_from_payload(value: object, location: str) -> AgentAction | None:
    """复用Action Parser重建动作，保证磁盘格式与模型输出协议一致。"""
    if value is None:
        return None
    payload = _require_object(value, location)
    parsed = parse_action(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    )
    if not parsed.is_valid:
        assert parsed.error is not None
        raise ValueError(
            f"{location} is invalid: {parsed.error.code.value}: "
            f"{parsed.error.message}"
        )
    assert parsed.action is not None
    return parsed.action


def _step_from_payload(value: object, location: str) -> AgentStepResult:
    """重建单步结果，并交叉核对原始文本、动作与状态快照。"""
    payload = _require_object(value, location)
    _require_exact_fields(
        payload,
        {
            "step_index",
            "raw_text",
            "outcome",
            "action",
            "observation",
            "error",
            "state_after",
        },
        location,
    )

    outcome_text = _require_string(payload["outcome"], f"{location}.outcome")
    try:
        outcome = StepOutcome(outcome_text)
    except ValueError as error:
        raise ValueError(f"{location}.outcome is unknown: {outcome_text}.") from error

    action = _action_from_payload(payload["action"], f"{location}.action")
    observation = (
        None
        if payload["observation"] is None
        else _observation_from_payload(
            payload["observation"],
            f"{location}.observation",
        )
    )
    state_after = _state_from_payload(
        payload["state_after"],
        f"{location}.state_after",
    )

    error_value = payload["error"]
    if error_value is None:
        error_code = None
        error_message = None
    else:
        error_payload = _require_object(error_value, f"{location}.error")
        _require_exact_fields(
            error_payload,
            {"code", "message"},
            f"{location}.error",
        )
        error_code = _require_string(
            error_payload["code"],
            f"{location}.error.code",
        )
        error_message = _require_string(
            error_payload["message"],
            f"{location}.error.message",
        )

    step_index = _require_int(payload["step_index"], f"{location}.step_index")
    if step_index != state_after.current_step:
        raise ValueError(f"{location}.step_index is inconsistent with state_after.")

    raw_text = _require_string(payload["raw_text"], f"{location}.raw_text")
    reparsed = parse_action(raw_text)
    if action is None:
        if reparsed.is_valid or reparsed.error is None:
            raise ValueError(f"{location}.raw_text does not match its empty action.")
        if error_code != reparsed.error.code.value:
            raise ValueError(f"{location}.error.code does not match raw_text.")
    elif not reparsed.is_valid or reparsed.action != action:
        raise ValueError(f"{location}.raw_text does not match its saved action.")

    # 这些关系跨越Action、Observation和State，单个dataclass无法独立检查。
    if outcome == StepOutcome.SEARCHED:
        if not isinstance(action, SearchAction) or observation is None:
            raise ValueError(f"{location} is missing searched-step data.")
        if observation.query != action.query:
            raise ValueError(f"{location}.observation.query does not match action.")
    elif outcome == StepOutcome.ANSWERED:
        if not isinstance(action, AnswerAction):
            raise ValueError(f"{location} is missing answered-step data.")
        expected_evidence = tuple(dict.fromkeys(action.evidence))
        if state_after.final_answer != action.answer:
            raise ValueError(f"{location}.state_after.final_answer does not match action.")
        if state_after.cited_evidence != expected_evidence:
            raise ValueError(f"{location}.state_after.cited_evidence does not match action.")

    return AgentStepResult(
        raw_text=raw_text,
        outcome=outcome,
        next_state=state_after,
        action=action,
        observation=observation,
        error_code=error_code,
        error_message=error_message,
    )


def trajectory_from_payload(value: object) -> Trajectory:
    """把一个版本化JSON对象严格重建为可继续使用的Trajectory。

    本函数不是简单的``Trajectory(**payload)``：磁盘内容属于不可信输入，
    必须逐层恢复不可变类型、执行字段约束，并核对冗余保存的配置和最终状态。
    """
    payload = _require_object(value, "trajectory")
    _require_exact_fields(
        payload,
        {
            "schema_version",
            "sample_id",
            "config",
            "initial_state",
            "steps",
            "final_state",
        },
        "trajectory",
    )

    schema_version = _require_int(payload["schema_version"], "schema_version")
    if schema_version != TRAJECTORY_SCHEMA_VERSION:
        raise ValueError(
            "unsupported trajectory schema version: "
            f"{schema_version}; expected {TRAJECTORY_SCHEMA_VERSION}."
        )

    config = _require_object(payload["config"], "trajectory.config")
    _require_exact_fields(
        config,
        {"top_k", "max_search_calls"},
        "trajectory.config",
    )
    top_k = _require_int(config["top_k"], "trajectory.config.top_k")
    max_search_calls = _require_int(
        config["max_search_calls"],
        "trajectory.config.max_search_calls",
    )
    initial_state = _state_from_payload(
        payload["initial_state"],
        "trajectory.initial_state",
    )
    if max_search_calls != initial_state.max_search_calls:
        raise ValueError("trajectory.config.max_search_calls is inconsistent.")

    step_values = _require_list(payload["steps"], "trajectory.steps")
    steps = tuple(
        _step_from_payload(step, f"trajectory.steps[{index}]")
        for index, step in enumerate(step_values)
    )
    trajectory = Trajectory(
        sample_id=_require_string(payload["sample_id"], "trajectory.sample_id"),
        top_k=top_k,
        initial_state=initial_state,
        steps=steps,
    )

    final_state = _state_from_payload(
        payload["final_state"],
        "trajectory.final_state",
    )
    if final_state != trajectory.current_state:
        raise ValueError("trajectory.final_state does not match the final step.")
    return trajectory
