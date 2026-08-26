"""Direct Baseline逐样本结果的严格恢复、原子JSONL写入与流式读取。"""

import json
import os
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import NoReturn

from budgetrag.baselines.direct import (
    DirectBaselineConfig,
    DirectBaselineResult,
    DirectPredictionErrorCode,
)


class DirectResultJsonlError(ValueError):
    """表示JSONL某一行无法恢复为可信Direct结果。"""

    def __init__(self, path: Path, line_number: int, message: str) -> None:
        self.path = path
        self.line_number = line_number
        super().__init__(f"{path}: line {line_number}: {message}")


class _DuplicateJsonKeyError(ValueError):
    """区分重复JSON字段与普通语法错误。"""


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """拒绝标准json.loads默认会静默覆盖的重复字段。"""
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
        raise TypeError(f"{location} must be an object.")
    return value


def _require_exact_fields(
    value: object,
    location: str,
    expected_fields: set[str],
) -> dict[str, object]:
    """要求对象字段精确匹配，防止拼写错误或未来字段被静默忽略。"""
    result = _require_object(value, location)
    actual_fields = set(result)
    if actual_fields != expected_fields:
        missing = sorted(expected_fields - actual_fields)
        extra = sorted(actual_fields - expected_fields)
        raise ValueError(
            f"{location} fields mismatch; missing={missing}, extra={extra}."
        )
    return result


def _require_string(value: object, location: str, *, allow_empty: bool) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{location} must be a string.")
    if not allow_empty and not value.strip():
        raise ValueError(f"{location} must be a non-empty string.")
    return value


def _optional_string(value: object, location: str) -> str | None:
    if value is None:
        return None
    return _require_string(value, location, allow_empty=False)


def _require_int(value: object, location: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{location} must be an integer.")
    return value


def _config_from_payload(value: object) -> DirectBaselineConfig:
    payload = _require_exact_fields(
        value,
        "config",
        {"model_id", "model_revision", "prompt_version", "max_new_tokens"},
    )
    return DirectBaselineConfig(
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
        max_new_tokens=_require_int(
            payload["max_new_tokens"],
            "config.max_new_tokens",
        ),
    )


def direct_result_from_payload(value: object) -> DirectBaselineResult:
    """把不可信JSON对象严格恢复为DirectBaselineResult。

    Payload中的total Token和normalized answer都是方便审计的冗余字段，读取时
    必须与基础字段重新计算的值一致，不能把它们当成第二份事实来源。
    """
    payload = _require_exact_fields(
        value,
        "result",
        {
            "schema_version",
            "method",
            "sample_id",
            "question",
            "prediction",
            "token_usage",
            "config",
        },
    )
    schema_version = _require_int(payload["schema_version"], "schema_version")
    if schema_version != 1:
        raise ValueError(
            f"unsupported Direct result schema version: {schema_version}"
        )
    method = _require_string(payload["method"], "method", allow_empty=False)
    if method != "direct_llm":
        raise ValueError(f"unsupported baseline method: {method}")

    prediction_payload = _require_exact_fields(
        payload["prediction"],
        "prediction",
        {"raw_output", "answer", "normalized_answer", "error"},
    )
    raw_output = _require_string(
        prediction_payload["raw_output"],
        "prediction.raw_output",
        allow_empty=True,
    )
    predicted_answer = _optional_string(
        prediction_payload["answer"],
        "prediction.answer",
    )
    normalized_answer = _optional_string(
        prediction_payload["normalized_answer"],
        "prediction.normalized_answer",
    )

    error_payload = prediction_payload["error"]
    error_code: DirectPredictionErrorCode | None = None
    error_message: str | None = None
    if error_payload is not None:
        error_object = _require_exact_fields(
            error_payload,
            "prediction.error",
            {"code", "message"},
        )
        error_code_value = _require_string(
            error_object["code"],
            "prediction.error.code",
            allow_empty=False,
        )
        try:
            error_code = DirectPredictionErrorCode(error_code_value)
        except ValueError as error:
            raise ValueError(
                f"unknown Direct prediction error code: {error_code_value}"
            ) from error
        error_message = _require_string(
            error_object["message"],
            "prediction.error.message",
            allow_empty=False,
        )

    token_payload = _require_exact_fields(
        payload["token_usage"],
        "token_usage",
        {"input", "generated", "total"},
    )
    input_tokens = _require_int(token_payload["input"], "token_usage.input")
    generated_tokens = _require_int(
        token_payload["generated"],
        "token_usage.generated",
    )
    total_tokens = _require_int(token_payload["total"], "token_usage.total")
    if total_tokens != input_tokens + generated_tokens:
        raise ValueError("token_usage.total does not match input + generated.")

    result = DirectBaselineResult(
        sample_id=_require_string(
            payload["sample_id"],
            "sample_id",
            allow_empty=False,
        ),
        question=_require_string(
            payload["question"],
            "question",
            allow_empty=False,
        ),
        raw_output=raw_output,
        predicted_answer=predicted_answer,
        normalized_answer=normalized_answer,
        input_token_count=input_tokens,
        generated_token_count=generated_tokens,
        config=_config_from_payload(payload["config"]),
        error_code=error_code,
        error_message=error_message,
    )

    # 成功预测只允许去除原始输出两端空白；失败预测必须确实是空输出。
    if result.is_valid and result.raw_output.strip() != result.predicted_answer:
        raise ValueError("prediction.answer does not match stripped raw_output.")
    if not result.is_valid and result.raw_output.strip():
        raise ValueError("empty_output error requires an empty raw_output.")
    return result


def _result_to_json(result: DirectBaselineResult) -> str:
    """生成键顺序稳定、无NaN扩展的紧凑JSON。"""
    return json.dumps(
        result.to_payload(),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def write_direct_results_jsonl(
    path: str | Path,
    results: Iterable[DirectBaselineResult],
) -> int:
    """原子写入同一配置下的不重复Direct结果，并返回样本数。"""
    destination = Path(path)
    if not destination.parent.is_dir():
        raise FileNotFoundError(
            f"Direct result output directory does not exist: {destination.parent}"
        )
    if not isinstance(results, Iterable):
        raise TypeError("results must be an iterable of DirectBaselineResult.")

    temporary_path: Path | None = None
    sample_ids: set[str] = set()
    expected_config: DirectBaselineConfig | None = None
    count = 0
    try:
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
                if not isinstance(result, DirectBaselineResult):
                    raise TypeError(
                        f"results[{index}] must be a DirectBaselineResult."
                    )
                if result.sample_id in sample_ids:
                    raise ValueError(f"duplicate Direct sample_id: {result.sample_id}")
                if expected_config is None:
                    expected_config = result.config
                elif result.config != expected_config:
                    raise ValueError("all Direct results must use the same config.")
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


def iter_direct_results_jsonl(
    path: str | Path,
) -> Iterator[DirectBaselineResult]:
    """严格流式读取Direct JSONL，并检查ID唯一和配置一致。"""
    source = Path(path)
    sample_ids: set[str] = set()
    expected_config: DirectBaselineConfig | None = None
    with source.open("r", encoding="utf-8", newline="") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            if not raw_line.strip():
                raise DirectResultJsonlError(source, line_number, "blank line")
            try:
                payload = json.loads(
                    raw_line,
                    object_pairs_hook=_unique_json_object,
                    parse_constant=_reject_non_standard_constant,
                )
            except ValueError as error:
                raise DirectResultJsonlError(
                    source,
                    line_number,
                    f"invalid JSON: {error}",
                ) from error

            try:
                result = direct_result_from_payload(payload)
                if result.sample_id in sample_ids:
                    raise ValueError(
                        f"duplicate Direct sample_id: {result.sample_id}"
                    )
                if expected_config is None:
                    expected_config = result.config
                elif result.config != expected_config:
                    raise ValueError(
                        "all Direct results must use the same config."
                    )
            except (TypeError, ValueError) as error:
                raise DirectResultJsonlError(
                    source,
                    line_number,
                    f"invalid Direct result payload: {error}",
                ) from error

            sample_ids.add(result.sample_id)
            yield result
