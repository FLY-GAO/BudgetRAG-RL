"""Fixed 2-Step结果的严格恢复、原子JSONL写入与流式读取。"""

import json
import os
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import NoReturn

from budgetrag.baselines.fixed_2step import (
    Fixed2MergedContext,
    Fixed2StepConfig,
    Fixed2StepErrorCode,
    Fixed2StepResult,
    merge_fixed_2step_observations,
)
from budgetrag.environment.action_parser import (
    ActionParseError,
    ActionParseErrorCode,
)
from budgetrag.environment.actions import SearchAction
from budgetrag.environment.observation import (
    ObservedDocument,
    ObservedSentence,
    SearchObservation,
)


class Fixed2StepResultJsonlError(ValueError):
    """表示JSONL某一行无法恢复为可信Fixed 2-Step结果。"""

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
    """精确检查字段，避免拼写错误或未知版本字段被静默忽略。"""
    result = _require_object(value, location)
    actual_fields = set(result)
    if actual_fields != expected_fields:
        missing = sorted(expected_fields - actual_fields)
        extra = sorted(actual_fields - expected_fields)
        raise ValueError(
            f"{location} fields mismatch; missing={missing}, extra={extra}."
        )
    return result


def _require_list(value: object, location: str) -> list[object]:
    if not isinstance(value, list):
        raise TypeError(f"{location} must be an array.")
    return value


def _require_string(value: object, location: str, *, allow_empty: bool) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{location} must be a string.")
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


def _require_int(value: object, location: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{location} must be an integer.")
    return value


def _require_number(value: object, location: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{location} must be a number.")
    return value


def _optional_bool(value: object, location: str) -> bool | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise TypeError(f"{location} must be a boolean or null.")
    return value


def _config_from_payload(value: object) -> Fixed2StepConfig:
    payload = _require_exact_fields(
        value,
        "config",
        {
            "model_id",
            "model_revision",
            "query_prompt_version",
            "answer_prompt_version",
            "query_max_new_tokens",
            "answer_max_new_tokens",
            "retriever",
        },
    )
    retriever = _require_exact_fields(
        payload["retriever"],
        "config.retriever",
        {"name", "query_strategy", "top_k", "fixed_search_calls"},
    )
    name = _require_string(
        retriever["name"],
        "config.retriever.name",
        allow_empty=False,
    )
    if name != "bm25":
        raise ValueError(f"unsupported Fixed 2-Step retriever: {name}")
    strategy = _require_string(
        retriever["query_strategy"],
        "config.retriever.query_strategy",
        allow_empty=False,
    )
    if strategy != "model_generated_second_query":
        raise ValueError(f"unsupported Fixed 2-Step query strategy: {strategy}")
    fixed_calls = _require_int(
        retriever["fixed_search_calls"],
        "config.retriever.fixed_search_calls",
    )
    if fixed_calls != 2:
        raise ValueError("config.retriever.fixed_search_calls must equal two.")
    return Fixed2StepConfig(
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
        query_prompt_version=_require_string(
            payload["query_prompt_version"],
            "config.query_prompt_version",
            allow_empty=False,
        ),
        answer_prompt_version=_require_string(
            payload["answer_prompt_version"],
            "config.answer_prompt_version",
            allow_empty=False,
        ),
        query_max_new_tokens=_require_int(
            payload["query_max_new_tokens"],
            "config.query_max_new_tokens",
        ),
        answer_max_new_tokens=_require_int(
            payload["answer_max_new_tokens"],
            "config.answer_max_new_tokens",
        ),
        top_k=_require_int(retriever["top_k"], "config.retriever.top_k"),
    )


def _sentence_from_payload(
    value: object,
    location: str,
    *,
    doc_id: str,
) -> ObservedSentence:
    payload = _require_exact_fields(
        value,
        location,
        {"sent_id", "evidence_id", "text"},
    )
    sent_id = _require_int(payload["sent_id"], f"{location}.sent_id")
    evidence_id = _require_string(
        payload["evidence_id"],
        f"{location}.evidence_id",
        allow_empty=False,
    )
    if evidence_id != f"{doc_id}:sent:{sent_id}":
        raise ValueError(
            f"{location}.evidence_id does not match doc_id and sent_id."
        )
    return ObservedSentence(
        sent_id=sent_id,
        evidence_id=evidence_id,
        text=_require_string(
            payload["text"],
            f"{location}.text",
            allow_empty=True,
        ),
    )


def _document_from_payload(value: object, location: str) -> ObservedDocument:
    payload = _require_exact_fields(
        value,
        location,
        {"rank", "score", "doc_id", "title", "sentences"},
    )
    doc_id = _require_string(
        payload["doc_id"],
        f"{location}.doc_id",
        allow_empty=False,
    )
    sentences = _require_list(payload["sentences"], f"{location}.sentences")
    return ObservedDocument(
        rank=_require_int(payload["rank"], f"{location}.rank"),
        score=_require_number(payload["score"], f"{location}.score"),
        doc_id=doc_id,
        title=_require_string(
            payload["title"],
            f"{location}.title",
            allow_empty=False,
        ),
        sentences=tuple(
            _sentence_from_payload(
                sentence,
                f"{location}.sentences[{index}]",
                doc_id=doc_id,
            )
            for index, sentence in enumerate(sentences)
        ),
    )


def _observation_from_payload(value: object, location: str) -> SearchObservation:
    payload = _require_exact_fields(
        value,
        location,
        {"query", "documents"},
    )
    documents = _require_list(payload["documents"], f"{location}.documents")
    return SearchObservation(
        query=_require_string(
            payload["query"],
            f"{location}.query",
            allow_empty=False,
        ),
        documents=tuple(
            _document_from_payload(document, f"{location}.documents[{index}]")
            for index, document in enumerate(documents)
        ),
    )


def _optional_search_action(value: object) -> SearchAction | None:
    if value is None:
        return None
    payload = _require_exact_fields(
        value,
        "second_query_generation.action",
        {"action", "query"},
    )
    action_name = _require_string(
        payload["action"],
        "second_query_generation.action.action",
        allow_empty=False,
    )
    if action_name != "search":
        raise ValueError("second query action must be search.")
    return SearchAction(
        _require_string(
            payload["query"],
            "second_query_generation.action.query",
            allow_empty=False,
        )
    )


def _optional_parse_error(value: object) -> ActionParseError | None:
    if value is None:
        return None
    payload = _require_exact_fields(
        value,
        "second_query_generation.parse_error",
        {"code", "message"},
    )
    code_value = _require_string(
        payload["code"],
        "second_query_generation.parse_error.code",
        allow_empty=False,
    )
    try:
        code = ActionParseErrorCode(code_value)
    except ValueError as error:
        raise ValueError(f"unknown Action Parser error code: {code_value}") from error
    return ActionParseError(
        code=code,
        message=_require_string(
            payload["message"],
            "second_query_generation.parse_error.message",
            allow_empty=False,
        ),
    )


def _optional_result_error(
    value: object,
) -> tuple[Fixed2StepErrorCode | None, str | None]:
    if value is None:
        return None, None
    payload = _require_exact_fields(value, "error", {"code", "message"})
    code_value = _require_string(
        payload["code"],
        "error.code",
        allow_empty=False,
    )
    try:
        code = Fixed2StepErrorCode(code_value)
    except ValueError as error:
        raise ValueError(f"unknown Fixed 2-Step error code: {code_value}") from error
    message = _require_string(
        payload["message"],
        "error.message",
        allow_empty=False,
    )
    return code, message


def _validate_merged_payload(value: object) -> None:
    """只检查保存的合并引用类型；内容稍后与重新计算结果完整比较。"""
    if value is None:
        return
    payload = _require_exact_fields(
        value,
        "retrieval.merged_context",
        {"documents", "duplicate_document_ids"},
    )
    documents = _require_list(
        payload["documents"],
        "retrieval.merged_context.documents",
    )
    for index, item in enumerate(documents):
        location = f"retrieval.merged_context.documents[{index}]"
        reference = _require_exact_fields(
            item,
            location,
            {"search_number", "doc_id", "rank"},
        )
        _require_int(reference["search_number"], f"{location}.search_number")
        _require_string(reference["doc_id"], f"{location}.doc_id", allow_empty=False)
        _require_int(reference["rank"], f"{location}.rank")
    duplicate_ids = _require_list(
        payload["duplicate_document_ids"],
        "retrieval.merged_context.duplicate_document_ids",
    )
    for index, doc_id in enumerate(duplicate_ids):
        _require_string(
            doc_id,
            f"retrieval.merged_context.duplicate_document_ids[{index}]",
            allow_empty=False,
        )


def _validate_retrieval_redundancy(payload: dict[str, object]) -> None:
    _require_int(payload["search_calls"], "retrieval.search_calls")
    _validate_merged_payload(payload["merged_context"])
    diagnostics = _require_exact_fields(
        payload["diagnostics"],
        "retrieval.diagnostics",
        {
            "duplicate_query",
            "retrieved_documents",
            "unique_documents",
            "duplicate_documents",
        },
    )
    _optional_bool(
        diagnostics["duplicate_query"],
        "retrieval.diagnostics.duplicate_query",
    )
    for field_name in (
        "retrieved_documents",
        "unique_documents",
        "duplicate_documents",
    ):
        _require_int(
            diagnostics[field_name],
            f"retrieval.diagnostics.{field_name}",
        )


def _token_counts_from_payload(
    value: object,
) -> tuple[int, int, int, int, int, int]:
    payload = _require_exact_fields(
        value,
        "token_usage",
        {
            "retrieved_context",
            "query_generation",
            "answer_generation",
            "input",
            "generated",
            "total",
        },
    )
    context = _require_exact_fields(
        payload["retrieved_context"],
        "token_usage.retrieved_context",
        {"first", "final", "total"},
    )
    query = _require_exact_fields(
        payload["query_generation"],
        "token_usage.query_generation",
        {"input", "generated", "total"},
    )
    answer = _require_exact_fields(
        payload["answer_generation"],
        "token_usage.answer_generation",
        {"input", "generated", "total"},
    )

    # 总数字稍后通过规范Payload完整对比；这里先阻止bool等宽松类型混入。
    for location, field_value in (
        ("token_usage.retrieved_context.total", context["total"]),
        ("token_usage.query_generation.total", query["total"]),
        ("token_usage.answer_generation.total", answer["total"]),
        ("token_usage.input", payload["input"]),
        ("token_usage.generated", payload["generated"]),
        ("token_usage.total", payload["total"]),
    ):
        _require_int(field_value, location)

    return (
        _require_int(context["first"], "token_usage.retrieved_context.first"),
        _require_int(context["final"], "token_usage.retrieved_context.final"),
        _require_int(query["input"], "token_usage.query_generation.input"),
        _require_int(
            query["generated"],
            "token_usage.query_generation.generated",
        ),
        _require_int(answer["input"], "token_usage.answer_generation.input"),
        _require_int(
            answer["generated"],
            "token_usage.answer_generation.generated",
        ),
    )


def fixed_2step_result_from_payload(value: object) -> Fixed2StepResult:
    """逐层重建可信结果，并核对所有可重算冗余字段。"""
    payload = _require_exact_fields(
        value,
        "result",
        {
            "schema_version",
            "method",
            "sample_id",
            "question",
            "retrieval",
            "second_query_generation",
            "prediction",
            "error",
            "token_usage",
            "config",
        },
    )
    schema_version = _require_int(payload["schema_version"], "schema_version")
    if schema_version != 1:
        raise ValueError(
            f"unsupported Fixed 2-Step result schema version: {schema_version}"
        )
    method = _require_string(payload["method"], "method", allow_empty=False)
    if method != "fixed_2step_rag":
        raise ValueError(f"unsupported baseline method: {method}")

    retrieval = _require_exact_fields(
        payload["retrieval"],
        "retrieval",
        {"search_calls", "first", "second", "merged_context", "diagnostics"},
    )
    _validate_retrieval_redundancy(retrieval)
    first_observation = _observation_from_payload(
        retrieval["first"],
        "retrieval.first",
    )
    second_observation = (
        _observation_from_payload(retrieval["second"], "retrieval.second")
        if retrieval["second"] is not None
        else None
    )
    merged_context: Fixed2MergedContext | None = (
        merge_fixed_2step_observations(first_observation, second_observation)
        if second_observation is not None
        else None
    )

    query_generation = _require_exact_fields(
        payload["second_query_generation"],
        "second_query_generation",
        {"raw_output", "action", "parse_error"},
    )
    prediction = _require_exact_fields(
        payload["prediction"],
        "prediction",
        {"raw_output", "answer", "normalized_answer"},
    )
    error_code, error_message = _optional_result_error(payload["error"])
    (
        first_context_tokens,
        final_context_tokens,
        query_input_tokens,
        query_generated_tokens,
        answer_input_tokens,
        answer_generated_tokens,
    ) = _token_counts_from_payload(payload["token_usage"])

    result = Fixed2StepResult(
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
        first_observation=first_observation,
        second_query_raw_output=_require_string(
            query_generation["raw_output"],
            "second_query_generation.raw_output",
            allow_empty=True,
        ),
        second_query_action=_optional_search_action(query_generation["action"]),
        second_observation=second_observation,
        merged_context=merged_context,
        answer_raw_output=_optional_string(
            prediction["raw_output"],
            "prediction.raw_output",
            allow_empty=True,
        ),
        predicted_answer=_optional_string(
            prediction["answer"],
            "prediction.answer",
            allow_empty=False,
        ),
        normalized_answer=_optional_string(
            prediction["normalized_answer"],
            "prediction.normalized_answer",
            allow_empty=True,
        ),
        first_context_token_count=first_context_tokens,
        final_context_token_count=final_context_tokens,
        query_input_token_count=query_input_tokens,
        query_generated_token_count=query_generated_tokens,
        answer_input_token_count=answer_input_tokens,
        answer_generated_token_count=answer_generated_tokens,
        config=_config_from_payload(payload["config"]),
        error_code=error_code,
        error_message=error_message,
        second_query_parse_error=_optional_parse_error(
            query_generation["parse_error"]
        ),
    )

    # 完整比较会同时核对Search Calls、合并引用、诊断和全部Token总数。
    if result.to_payload() != payload:
        raise ValueError("payload does not match canonical Fixed 2-Step result.")
    return result


def _result_to_json(result: Fixed2StepResult) -> str:
    """生成键顺序稳定、禁止NaN扩展的单行紧凑JSON。"""
    return json.dumps(
        result.to_payload(),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def write_fixed_2step_results_jsonl(
    path: str | Path,
    results: Iterable[Fixed2StepResult],
) -> int:
    """原子写入同一配置下的不重复结果，并返回成功写入的样本数。

    写入期间目标文件保持不变；只有所有结果均通过类型、样本ID和配置检查，
    且临时文件已经刷新到磁盘后，才使用``os.replace``一次替换目标文件。
    """
    destination = Path(path)
    if not destination.parent.is_dir():
        raise FileNotFoundError(
            "Fixed 2-Step output directory does not exist: "
            f"{destination.parent}"
        )
    if not isinstance(results, Iterable):
        raise TypeError("results must be an iterable of Fixed2StepResult.")

    temporary_path: Path | None = None
    sample_ids: set[str] = set()
    expected_config: Fixed2StepConfig | None = None
    count = 0
    try:
        # 临时文件和目标文件位于同一目录，避免os.replace跨文件系统失去原子性。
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
                if not isinstance(result, Fixed2StepResult):
                    raise TypeError(
                        f"results[{index}] must be a Fixed2StepResult."
                    )
                if result.sample_id in sample_ids:
                    raise ValueError(
                        f"duplicate Fixed 2-Step sample_id: {result.sample_id}"
                    )
                if expected_config is None:
                    expected_config = result.config
                elif result.config != expected_config:
                    raise ValueError(
                        "all Fixed 2-Step results must use the same config."
                    )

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
        # 任意校验、序列化或迭代异常都只清理临时文件，不破坏旧目标文件。
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def iter_fixed_2step_results_jsonl(
    path: str | Path,
) -> Iterator[Fixed2StepResult]:
    """逐行严格恢复结果，并检查文件内样本ID唯一、配置一致。"""
    source = Path(path)
    sample_ids: set[str] = set()
    expected_config: Fixed2StepConfig | None = None
    with source.open("r", encoding="utf-8", newline="") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            if not raw_line.strip():
                raise Fixed2StepResultJsonlError(
                    source,
                    line_number,
                    "blank line",
                )
            try:
                payload = json.loads(
                    raw_line,
                    object_pairs_hook=_unique_json_object,
                    parse_constant=_reject_non_standard_constant,
                )
            except ValueError as error:
                raise Fixed2StepResultJsonlError(
                    source,
                    line_number,
                    f"invalid JSON: {error}",
                ) from error

            try:
                result = fixed_2step_result_from_payload(payload)
                if result.sample_id in sample_ids:
                    raise ValueError(
                        f"duplicate Fixed 2-Step sample_id: {result.sample_id}"
                    )
                if expected_config is None:
                    expected_config = result.config
                elif result.config != expected_config:
                    raise ValueError(
                        "all Fixed 2-Step results must use the same config."
                    )
            except (TypeError, ValueError) as error:
                raise Fixed2StepResultJsonlError(
                    source,
                    line_number,
                    f"invalid Fixed 2-Step result payload: {error}",
                ) from error

            sample_ids.add(result.sample_id)
            yield result
