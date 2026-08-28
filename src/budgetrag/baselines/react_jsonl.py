"""ReAct结果的严格恢复、原子JSONL写入与流式读取。"""

import json
import os
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import NoReturn

from budgetrag.agents.qwen import GenerationResult
from budgetrag.agents.runner import AgentLoopResult, AgentLoopStopReason
from budgetrag.baselines.react import (
    REACT_RESULT_SCHEMA_VERSION,
    ReActConfig,
    ReActResult,
)
from budgetrag.environment.episode import TerminationReason
from budgetrag.trajectories.schema import Trajectory
from budgetrag.trajectories.serialization import trajectory_from_payload


class ReActResultJsonlError(ValueError):
    """表示JSONL某一行无法恢复为可信ReAct结果。"""

    def __init__(self, path: Path, line_number: int, message: str) -> None:
        self.path = path
        self.line_number = line_number
        super().__init__(f"{path}: line {line_number}: {message}")


class _DuplicateJsonKeyError(ValueError):
    """区分重复JSON字段与普通语法错误。"""


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """拒绝``json.loads``默认会静默覆盖的重复字段。"""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateJsonKeyError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _reject_non_standard_constant(value: str) -> NoReturn:
    """拒绝NaN和Infinity等不属于标准JSON的扩展常量。"""
    raise ValueError(f"non-standard JSON constant: {value}")


def _require_object(value: object, location: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{location} must be an object.")
    if any(not isinstance(key, str) for key in value):
        raise ValueError(f"{location} must only contain string keys.")
    return value


def _require_exact_fields(
    value: object,
    location: str,
    expected_fields: set[str],
) -> dict[str, object]:
    """拒绝缺失或未知字段，避免不同Schema版本被静默混用。"""
    payload = _require_object(value, location)
    actual_fields = set(payload)
    if actual_fields != expected_fields:
        missing = sorted(expected_fields - actual_fields)
        extra = sorted(actual_fields - expected_fields)
        raise ValueError(
            f"{location} fields mismatch; missing={missing}, extra={extra}."
        )
    return payload


def _require_int(value: object, location: str) -> int:
    """显式拒绝bool，防止Python中的``True == 1``绕过冗余值核对。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{location} must be an integer.")
    return value


def _require_non_negative_int(value: object, location: str) -> int:
    result = _require_int(value, location)
    if result < 0:
        raise ValueError(f"{location} must not be negative.")
    return result


def _require_bool(value: object, location: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{location} must be a boolean.")
    return value


def _require_string(
    value: object,
    location: str,
    *,
    allow_empty: bool,
) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{location} must be a string.")
    if not allow_empty and not value.strip():
        raise ValueError(f"{location} must be a non-empty string.")
    return value


def _optional_string(
    value: object,
    location: str,
    *,
    allow_empty: bool,
) -> str | None:
    if value is None:
        return None
    return _require_string(value, location, allow_empty=allow_empty)


def _require_list(value: object, location: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{location} must be an array.")
    return value


def _config_from_payload(value: object) -> ReActConfig:
    payload = _require_exact_fields(
        value,
        "config",
        {
            "model_id",
            "model_revision",
            "prompt_version",
            "max_new_tokens",
            "agent",
            "retriever",
        },
    )
    agent = _require_exact_fields(
        payload["agent"],
        "config.agent",
        {"max_steps", "max_search_calls"},
    )
    retriever = _require_exact_fields(
        payload["retriever"],
        "config.retriever",
        {"name", "query_strategy", "top_k"},
    )
    retriever_name = _require_string(
        retriever["name"],
        "config.retriever.name",
        allow_empty=False,
    )
    if retriever_name != "bm25":
        raise ValueError(f"unsupported ReAct retriever: {retriever_name}")
    query_strategy = _require_string(
        retriever["query_strategy"],
        "config.retriever.query_strategy",
        allow_empty=False,
    )
    if query_strategy != "model_generated_dynamic":
        raise ValueError(f"unsupported ReAct query strategy: {query_strategy}")

    return ReActConfig(
        top_k=_require_int(retriever["top_k"], "config.retriever.top_k"),
        max_search_calls=_require_int(
            agent["max_search_calls"],
            "config.agent.max_search_calls",
        ),
        max_steps=_require_int(agent["max_steps"], "config.agent.max_steps"),
        max_new_tokens=_require_int(
            payload["max_new_tokens"],
            "config.max_new_tokens",
        ),
        model_id=_require_string(
            payload["model_id"],
            "config.model_id",
            allow_empty=False,
        ),
        model_revision=_require_string(
            payload["model_revision"],
            "config.model_revision",
            allow_empty=False,
        ),
        prompt_version=_require_string(
            payload["prompt_version"],
            "config.prompt_version",
            allow_empty=False,
        ),
    )


def _validate_trajectory_evidence_ids(trajectory: Trajectory) -> None:
    """检查Observation中的句子坐标与所在文档ID保持一致。"""
    for step_index, step in enumerate(trajectory.steps, start=1):
        if step.observation is None:
            continue
        for document in step.observation.documents:
            for sentence in document.sentences:
                expected = f"{document.doc_id}:sent:{sentence.sent_id}"
                if sentence.evidence_id != expected:
                    raise ValueError(
                        "trajectory evidence_id does not match doc_id and sent_id "
                        f"at step {step_index}."
                    )


def _validate_prediction(value: object) -> None:
    payload = _require_exact_fields(
        value,
        "prediction",
        {"answer", "normalized_answer", "cited_evidence"},
    )
    _optional_string(payload["answer"], "prediction.answer", allow_empty=False)
    _optional_string(
        payload["normalized_answer"],
        "prediction.normalized_answer",
        allow_empty=True,
    )
    cited = _require_list(payload["cited_evidence"], "prediction.cited_evidence")
    for index, evidence_id in enumerate(cited):
        _require_string(
            evidence_id,
            f"prediction.cited_evidence[{index}]",
            allow_empty=False,
        )


def _stop_reason_from_payload(value: object) -> AgentLoopStopReason:
    payload = _require_exact_fields(
        value,
        "termination",
        {
            "is_valid_prediction",
            "runner_stop_reason",
            "environment_reason",
            "failure_code",
        },
    )
    _require_bool(
        payload["is_valid_prediction"],
        "termination.is_valid_prediction",
    )
    stop_text = _require_string(
        payload["runner_stop_reason"],
        "termination.runner_stop_reason",
        allow_empty=False,
    )
    try:
        stop_reason = AgentLoopStopReason(stop_text)
    except ValueError as error:
        raise ValueError(f"unknown ReAct runner stop reason: {stop_text}") from error

    environment_text = _optional_string(
        payload["environment_reason"],
        "termination.environment_reason",
        allow_empty=False,
    )
    if environment_text is not None:
        try:
            TerminationReason(environment_text)
        except ValueError as error:
            raise ValueError(
                f"unknown ReAct environment reason: {environment_text}"
            ) from error
    _optional_string(
        payload["failure_code"],
        "termination.failure_code",
        allow_empty=False,
    )
    return stop_reason


def _validate_behavior(value: object) -> None:
    payload = _require_exact_fields(
        value,
        "behavior",
        {
            "action_count",
            "search_calls",
            "duplicate_queries",
            "retrieved_documents",
            "unique_documents",
            "duplicate_documents",
        },
    )
    for field_name, field_value in payload.items():
        _require_non_negative_int(field_value, f"behavior.{field_name}")


def _generations_from_payload(
    value: object,
    trajectory: Trajectory,
) -> tuple[GenerationResult, ...]:
    payload = _require_exact_fields(
        value,
        "token_usage",
        {"steps", "input", "generated", "total"},
    )
    step_values = _require_list(payload["steps"], "token_usage.steps")
    generations: list[GenerationResult] = []
    for index, step_value in enumerate(step_values, start=1):
        step = _require_exact_fields(
            step_value,
            f"token_usage.steps[{index - 1}]",
            {"step_index", "input", "generated", "total"},
        )
        step_index = _require_int(
            step["step_index"],
            f"token_usage.steps[{index - 1}].step_index",
        )
        if step_index != index:
            raise ValueError("token_usage step indexes must be contiguous.")
        input_tokens = _require_non_negative_int(
            step["input"],
            f"token_usage.steps[{index - 1}].input",
        )
        generated_tokens = _require_non_negative_int(
            step["generated"],
            f"token_usage.steps[{index - 1}].generated",
        )
        stored_total = _require_non_negative_int(
            step["total"],
            f"token_usage.steps[{index - 1}].total",
        )
        if stored_total != input_tokens + generated_tokens:
            raise ValueError("token_usage step total is inconsistent.")
        if index > len(trajectory.steps):
            raise ValueError("token_usage contains more steps than trajectory.")
        generations.append(
            GenerationResult(
                raw_text=trajectory.steps[index - 1].raw_text,
                input_token_count=input_tokens,
                generated_token_count=generated_tokens,
            )
        )

    # 先做类型检查，防止bool等宽松值在最终字典比较中冒充整数。
    _require_non_negative_int(payload["input"], "token_usage.input")
    _require_non_negative_int(payload["generated"], "token_usage.generated")
    _require_non_negative_int(payload["total"], "token_usage.total")
    return tuple(generations)


def react_result_from_payload(value: object) -> ReActResult:
    """逐层恢复可信ReAct结果，并完整核对所有冗余字段。"""
    payload = _require_exact_fields(
        value,
        "result",
        {
            "schema_version",
            "method",
            "sample_id",
            "question",
            "config",
            "trajectory",
            "prediction",
            "termination",
            "behavior",
            "token_usage",
        },
    )
    schema_version = _require_int(payload["schema_version"], "schema_version")
    if schema_version != REACT_RESULT_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported ReAct result schema version: {schema_version}"
        )
    method = _require_string(payload["method"], "method", allow_empty=False)
    if method != "react_agent":
        raise ValueError(f"unsupported baseline method: {method}")
    _require_string(payload["sample_id"], "sample_id", allow_empty=False)
    _require_string(payload["question"], "question", allow_empty=False)

    config = _config_from_payload(payload["config"])
    trajectory = trajectory_from_payload(payload["trajectory"])
    _validate_trajectory_evidence_ids(trajectory)
    _validate_prediction(payload["prediction"])
    stop_reason = _stop_reason_from_payload(payload["termination"])
    _validate_behavior(payload["behavior"])
    generations = _generations_from_payload(payload["token_usage"], trajectory)

    loop = AgentLoopResult(
        trajectory=trajectory,
        generations=generations,
        max_steps=config.max_steps,
        max_new_tokens=config.max_new_tokens,
        stop_reason=stop_reason,
    )
    result = ReActResult(loop=loop, config=config)

    # 规范Payload完整比较同时核对样本、问题、预测、终止和全部冗余成本。
    if result.to_payload() != payload:
        raise ValueError("payload does not match canonical ReAct result.")
    return result


def _result_to_json(result: ReActResult) -> str:
    """生成键顺序稳定、禁止NaN扩展的紧凑JSON。"""
    return json.dumps(
        result.to_payload(),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def write_react_results_jsonl(
    path: str | Path,
    results: Iterable[ReActResult],
) -> int:
    """原子写入同一配置下的不重复ReAct结果，并返回样本数。

    所有内容先写入目标同目录的临时文件。只有完整迭代、校验并同步到
    磁盘后才替换目标，因此批量生成中途失败不会破坏旧的完整结果。
    """
    destination = Path(path)
    if not destination.parent.is_dir():
        raise FileNotFoundError(
            f"ReAct output directory does not exist: {destination.parent}"
        )
    if not isinstance(results, Iterable):
        raise TypeError("results must be an iterable of ReActResult.")

    temporary_path: Path | None = None
    sample_ids: set[str] = set()
    expected_config: ReActConfig | None = None
    count = 0
    try:
        # 临时文件和目标必须位于同一文件系统，os.replace才具有原子语义。
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            for index, result in enumerate(results):
                if not isinstance(result, ReActResult):
                    raise TypeError(f"results[{index}] must be a ReActResult.")
                if result.sample_id in sample_ids:
                    raise ValueError(
                        f"duplicate ReAct sample_id: {result.sample_id}"
                    )
                if expected_config is None:
                    expected_config = result.config
                elif result.config != expected_config:
                    raise ValueError("all ReAct results must use the same config.")

                sample_ids.add(result.sample_id)
                stream.write(_result_to_json(result))
                stream.write("\n")
                count += 1

            if count == 0:
                raise ValueError("results must not be empty.")
            stream.flush()
            os.fsync(stream.fileno())

        os.replace(temporary_path, destination)
        temporary_path = None
        return count
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def iter_react_results_jsonl(path: str | Path) -> Iterator[ReActResult]:
    """逐行严格恢复ReAct结果，并检查样本ID和整批配置。"""
    source = Path(path)
    sample_ids: set[str] = set()
    expected_config: ReActConfig | None = None
    with source.open("r", encoding="utf-8", newline="") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            if not raw_line.strip():
                raise ReActResultJsonlError(source, line_number, "blank line")
            try:
                payload = json.loads(
                    raw_line,
                    object_pairs_hook=_unique_json_object,
                    parse_constant=_reject_non_standard_constant,
                )
            except ValueError as error:
                raise ReActResultJsonlError(
                    source,
                    line_number,
                    f"invalid JSON: {error}",
                ) from error

            try:
                result = react_result_from_payload(payload)
                if result.sample_id in sample_ids:
                    raise ValueError(
                        f"duplicate ReAct sample_id: {result.sample_id}"
                    )
                if expected_config is None:
                    expected_config = result.config
                elif result.config != expected_config:
                    raise ValueError("all ReAct results must use the same config.")
            except (TypeError, ValueError) as error:
                raise ReActResultJsonlError(
                    source,
                    line_number,
                    f"invalid ReAct result payload: {error}",
                ) from error

            sample_ids.add(result.sample_id)
            yield result
