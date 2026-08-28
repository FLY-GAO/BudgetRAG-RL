"""Fixed RAG逐样本结果的严格恢复、原子JSONL写入与流式读取。"""

import json
import os
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import NoReturn

from budgetrag.baselines.fixed_rag import (
    FixedRAGConfig,
    FixedRAGPredictionErrorCode,
    FixedRAGResult,
)
from budgetrag.environment.observation import (
    ObservedDocument,
    ObservedSentence,
    SearchObservation,
)


class FixedRAGResultJsonlError(ValueError):
    """表示JSONL某一行无法恢复为可信Fixed RAG结果。"""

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
    """要求对象字段精确匹配，避免拼写错误或版本漂移被静默忽略。"""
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


def _optional_string(value: object, location: str) -> str | None:
    if value is None:
        return None
    return _require_string(value, location, allow_empty=False)


def _require_int(value: object, location: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{location} must be an integer.")
    return value


def _require_number(value: object, location: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{location} must be a number.")
    return value


def _config_from_payload(value: object) -> FixedRAGConfig:
    payload = _require_exact_fields(
        value,
        "config",
        {
            "model_id",
            "model_revision",
            "prompt_version",
            "max_new_tokens",
            "retriever",
        },
    )
    retriever = _require_exact_fields(
        payload["retriever"],
        "config.retriever",
        {"name", "query_strategy", "top_k"},
    )
    name = _require_string(
        retriever["name"],
        "config.retriever.name",
        allow_empty=False,
    )
    if name != "bm25":
        raise ValueError(f"unsupported Fixed RAG retriever: {name}")
    query_strategy = _require_string(
        retriever["query_strategy"],
        "config.retriever.query_strategy",
        allow_empty=False,
    )
    if query_strategy != "original_question":
        raise ValueError(
            f"unsupported Fixed RAG query strategy: {query_strategy}"
        )
    return FixedRAGConfig(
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
    expected_evidence_id = f"{doc_id}:sent:{sent_id}"
    if evidence_id != expected_evidence_id:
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
    sentence_values = _require_list(
        payload["sentences"],
        f"{location}.sentences",
    )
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
            for index, sentence in enumerate(sentence_values)
        ),
    )


def _observation_from_retrieval_payload(value: object) -> SearchObservation:
    payload = _require_exact_fields(
        value,
        "retrieval",
        {"search_calls", "query", "documents"},
    )
    search_calls = _require_int(payload["search_calls"], "retrieval.search_calls")
    if search_calls != 1:
        raise ValueError("Fixed RAG retrieval.search_calls must equal one.")
    document_values = _require_list(
        payload["documents"],
        "retrieval.documents",
    )
    return SearchObservation(
        query=_require_string(
            payload["query"],
            "retrieval.query",
            allow_empty=False,
        ),
        documents=tuple(
            _document_from_payload(document, f"retrieval.documents[{index}]")
            for index, document in enumerate(document_values)
        ),
    )


def fixed_rag_result_from_payload(value: object) -> FixedRAGResult:
    """把不可信JSON对象逐层恢复为FixedRAGResult。

    ``total``和规范化答案可以从基础字段重算，因此必须交叉核对。Retrieved
    Context Token需要固定Tokenizer才能重算，本函数只验证其类型和领域范围，
    不在读取结果时偷偷加载模型依赖或伪造“精确重算”。
    """
    payload = _require_exact_fields(
        value,
        "result",
        {
            "schema_version",
            "method",
            "sample_id",
            "question",
            "retrieval",
            "prediction",
            "token_usage",
            "config",
        },
    )
    schema_version = _require_int(payload["schema_version"], "schema_version")
    if schema_version != 1:
        raise ValueError(
            f"unsupported Fixed RAG result schema version: {schema_version}"
        )
    method = _require_string(payload["method"], "method", allow_empty=False)
    if method != "fixed_rag":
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
    error_code: FixedRAGPredictionErrorCode | None = None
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
            error_code = FixedRAGPredictionErrorCode(error_code_value)
        except ValueError as error:
            raise ValueError(
                f"unknown Fixed RAG prediction error code: {error_code_value}"
            ) from error
        error_message = _require_string(
            error_object["message"],
            "prediction.error.message",
            allow_empty=False,
        )

    token_payload = _require_exact_fields(
        payload["token_usage"],
        "token_usage",
        {"retrieved_context", "input", "generated", "total"},
    )
    retrieved_context_tokens = _require_int(
        token_payload["retrieved_context"],
        "token_usage.retrieved_context",
    )
    input_tokens = _require_int(token_payload["input"], "token_usage.input")
    generated_tokens = _require_int(
        token_payload["generated"],
        "token_usage.generated",
    )
    total_tokens = _require_int(token_payload["total"], "token_usage.total")
    if total_tokens != input_tokens + generated_tokens:
        raise ValueError("token_usage.total does not match input + generated.")

    result = FixedRAGResult(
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
        observation=_observation_from_retrieval_payload(payload["retrieval"]),
        raw_output=raw_output,
        predicted_answer=predicted_answer,
        normalized_answer=normalized_answer,
        retrieved_context_token_count=retrieved_context_tokens,
        input_token_count=input_tokens,
        generated_token_count=generated_tokens,
        config=_config_from_payload(payload["config"]),
        error_code=error_code,
        error_message=error_message,
    )

    # 只允许去除模型原始输出两端空白；不能在落盘或读取时猜测答案。
    if result.is_valid and result.raw_output.strip() != result.predicted_answer:
        raise ValueError("prediction.answer does not match stripped raw_output.")
    if not result.is_valid and result.raw_output.strip():
        raise ValueError("empty_output error requires an empty raw_output.")
    return result


def _result_to_json(result: FixedRAGResult) -> str:
    """生成键顺序稳定、无NaN扩展的紧凑JSON。"""
    return json.dumps(
        result.to_payload(),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def write_fixed_rag_results_jsonl(
    path: str | Path,
    results: Iterable[FixedRAGResult],
) -> int:
    """原子写入同一配置下的不重复Fixed RAG结果，并返回样本数。"""
    destination = Path(path)
    if not destination.parent.is_dir():
        raise FileNotFoundError(
            f"Fixed RAG output directory does not exist: {destination.parent}"
        )
    if not isinstance(results, Iterable):
        raise TypeError("results must be an iterable of FixedRAGResult.")

    temporary_path: Path | None = None
    sample_ids: set[str] = set()
    expected_config: FixedRAGConfig | None = None
    count = 0
    try:
        # 临时文件必须与目标同目录，才能保证os.replace不跨文件系统。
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
                if not isinstance(result, FixedRAGResult):
                    raise TypeError(
                        f"results[{index}] must be a FixedRAGResult."
                    )
                if result.sample_id in sample_ids:
                    raise ValueError(
                        f"duplicate Fixed RAG sample_id: {result.sample_id}"
                    )
                if expected_config is None:
                    expected_config = result.config
                elif result.config != expected_config:
                    raise ValueError(
                        "all Fixed RAG results must use the same config."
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
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def iter_fixed_rag_results_jsonl(
    path: str | Path,
) -> Iterator[FixedRAGResult]:
    """严格流式读取Fixed RAG JSONL，并检查ID唯一和配置一致。"""
    source = Path(path)
    sample_ids: set[str] = set()
    expected_config: FixedRAGConfig | None = None
    with source.open("r", encoding="utf-8", newline="") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            if not raw_line.strip():
                raise FixedRAGResultJsonlError(source, line_number, "blank line")
            try:
                payload = json.loads(
                    raw_line,
                    object_pairs_hook=_unique_json_object,
                    parse_constant=_reject_non_standard_constant,
                )
            except ValueError as error:
                raise FixedRAGResultJsonlError(
                    source,
                    line_number,
                    f"invalid JSON: {error}",
                ) from error

            try:
                result = fixed_rag_result_from_payload(payload)
                if result.sample_id in sample_ids:
                    raise ValueError(
                        f"duplicate Fixed RAG sample_id: {result.sample_id}"
                    )
                if expected_config is None:
                    expected_config = result.config
                elif result.config != expected_config:
                    raise ValueError(
                        "all Fixed RAG results must use the same config."
                    )
            except (TypeError, ValueError) as error:
                raise FixedRAGResultJsonlError(
                    source,
                    line_number,
                    f"invalid Fixed RAG result payload: {error}",
                ) from error

            sample_ids.add(result.sample_id)
            yield result
