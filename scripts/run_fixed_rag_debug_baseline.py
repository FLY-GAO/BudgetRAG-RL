"""在固定HotpotQA Debug前N条样本上运行可追溯的Fixed RAG。"""

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch

from budgetrag.agents.qwen import QwenGenerator
from budgetrag.baselines.fixed_rag import (
    FIXED_RAG_PROMPT_VERSION,
    FixedRAGConfig,
    FixedRAGGenerator,
)
from budgetrag.baselines.fixed_rag_batch import (
    FixedRAGBatchEvaluation,
    FixedRAGGenerationInput,
    FixedRAGGold,
    evaluate_fixed_rag_batch,
    run_fixed_rag_batch,
)
from budgetrag.baselines.fixed_rag_jsonl import write_fixed_rag_results_jsonl
from budgetrag.retrieval.bm25 import BM25Index


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = (
    PROJECT_ROOT / "configs/evaluation/fixed_rag_debug_first10_v1.json"
)


@dataclass(frozen=True, slots=True)
class PreparedFixedRAGExperiment:
    """保存无GPU预检后的生成输入；这里故意没有任何Gold字段。"""

    config: dict[str, Any]
    config_path: Path
    raw_manifest_path: Path
    split_manifest_path: Path
    corpus_manifest_path: Path
    corpus_path: Path
    train_paths: tuple[Path, ...]
    debug_split_size: int
    inputs: tuple[FixedRAGGenerationInput, ...]
    baseline_config: FixedRAGConfig
    output_dir: Path


def _load_json_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _require_exact_fields(
    value: object,
    location: str,
    expected_fields: set[str],
) -> dict[str, Any]:
    """严格校验配置字段，避免拼写错误被静默忽略。"""
    if not isinstance(value, dict):
        raise TypeError(f"{location} must be an object.")
    actual_fields = set(value)
    if actual_fields != expected_fields:
        missing = sorted(expected_fields - actual_fields)
        extra = sorted(actual_fields - expected_fields)
        raise ValueError(
            f"{location} fields mismatch; missing={missing}, extra={extra}."
        )
    return value


def _require_non_empty_string(value: object, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location} must be a non-empty string.")
    return value.strip()


def _require_positive_int(value: object, location: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{location} must be a positive integer.")
    return value


def _validate_run_config(value: object) -> dict[str, Any]:
    """验证样本、Retriever、模型、生成和输出的完整固定配置。"""
    config = _require_exact_fields(
        value,
        "config",
        {
            "schema_version",
            "run_name",
            "status",
            "dataset",
            "retriever",
            "model",
            "generation",
            "output_dir",
        },
    )
    if config["schema_version"] != 1:
        raise ValueError("config.schema_version must be 1.")
    _require_non_empty_string(config["run_name"], "config.run_name")
    if config["status"] != "development_diagnostic":
        raise ValueError("config.status must be development_diagnostic.")

    dataset = _require_exact_fields(
        config["dataset"],
        "config.dataset",
        {
            "raw_manifest",
            "split_manifest",
            "corpus_manifest",
            "split",
            "selection",
            "sample_count",
        },
    )
    for field_name in ("raw_manifest", "split_manifest", "corpus_manifest"):
        _require_non_empty_string(
            dataset[field_name],
            f"config.dataset.{field_name}",
        )
    if dataset["split"] != "debug" or dataset["selection"] != "first_n":
        raise ValueError(
            "config.dataset must select first_n samples from the debug split."
        )
    _require_positive_int(dataset["sample_count"], "config.dataset.sample_count")

    retriever = _require_exact_fields(
        config["retriever"],
        "config.retriever",
        {"name", "query_strategy", "top_k"},
    )
    if retriever["name"] != "bm25":
        raise ValueError("config.retriever.name must be bm25.")
    if retriever["query_strategy"] != "original_question":
        raise ValueError(
            "config.retriever.query_strategy must be original_question."
        )
    _require_positive_int(retriever["top_k"], "config.retriever.top_k")

    model = _require_exact_fields(
        config["model"],
        "config.model",
        {"model_id", "model_revision", "prompt_version"},
    )
    _require_non_empty_string(model["model_id"], "config.model.model_id")
    _require_non_empty_string(
        model["model_revision"],
        "config.model.model_revision",
    )
    if model["prompt_version"] != FIXED_RAG_PROMPT_VERSION:
        raise ValueError(
            f"config.model.prompt_version must be {FIXED_RAG_PROMPT_VERSION}."
        )

    generation = _require_exact_fields(
        config["generation"],
        "config.generation",
        {"max_new_tokens", "do_sample"},
    )
    _require_positive_int(
        generation["max_new_tokens"],
        "config.generation.max_new_tokens",
    )
    if generation["do_sample"] is not False:
        raise ValueError("config.generation.do_sample must be false.")
    _require_non_empty_string(config["output_dir"], "config.output_dir")
    return config


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_project_path(project_root: Path, relative_path: object) -> Path:
    """只允许仓库内相对路径，防止错误配置写到项目目录之外。"""
    path_text = _require_non_empty_string(relative_path, "project path")
    candidate = (project_root / path_text).resolve()
    try:
        candidate.relative_to(project_root.resolve())
    except ValueError as error:
        raise ValueError(f"Path escapes project root: {path_text}") from error
    return candidate


def _select_sample_ids(
    split_manifest: Mapping[str, Any],
    sample_count: int,
) -> list[str]:
    """严格按Split Manifest顺序选择样本，不依赖Parquet或JSONL顺序。"""
    debug_ids = split_manifest["splits"]["debug"]["ids"]
    if not isinstance(debug_ids, list) or any(
        not isinstance(sample_id, str) or not sample_id.strip()
        for sample_id in debug_ids
    ):
        raise ValueError("Debug split must contain valid sample IDs.")
    if sample_count > len(debug_ids):
        raise ValueError(
            f"Requested {sample_count} samples, but Debug has {len(debug_ids)}."
        )
    selected = debug_ids[:sample_count]
    if len(selected) != len(set(selected)):
        raise ValueError("Selected Debug sample IDs must be unique.")
    return selected


def _validate_train_files(
    raw_manifest: Mapping[str, Any],
    project_root: Path,
) -> tuple[Path, ...]:
    """定位并按Manifest大小、SHA256验证原始Train Parquet。"""
    raw_root = _resolve_project_path(
        project_root,
        raw_manifest["storage"]["raw_root"],
    )
    file_infos = raw_manifest["splits"]["train"]["files"]
    train_paths = tuple(
        _resolve_project_path(raw_root, file_info["path"])
        for file_info in file_infos
    )
    missing_paths = [path for path in train_paths if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(f"Missing Train Parquet files: {missing_paths}")
    for index, (parquet_path, file_info) in enumerate(
        zip(train_paths, file_infos, strict=True)
    ):
        expected_size = _require_positive_int(
            file_info["size_bytes"],
            f"raw train file {index} size_bytes",
        )
        expected_hash = _require_non_empty_string(
            file_info["sha256"],
            f"raw train file {index} sha256",
        )
        if parquet_path.stat().st_size != expected_size:
            raise ValueError(f"Train Parquet size mismatch: {parquet_path}")
        if _file_sha256(parquet_path) != expected_hash:
            raise ValueError(f"Train Parquet SHA256 mismatch: {parquet_path}")
    return train_paths


def _load_questions(
    sample_ids: Sequence[str],
    train_paths: Sequence[Path],
) -> dict[str, str]:
    """生成前只扫描id/question列，不把Gold读取到进程数据流。"""
    requested_ids = set(sample_ids)
    questions: dict[str, str] = {}
    for parquet_path in train_paths:
        parquet_file = pq.ParquetFile(parquet_path)
        for batch in parquet_file.iter_batches(
            columns=["id", "question"],
            batch_size=1024,
        ):
            for sample in batch.to_pylist():
                sample_id = sample["id"]
                if sample_id not in requested_ids:
                    continue
                if sample_id in questions:
                    raise ValueError(f"Duplicate sample ID in Parquet: {sample_id}")
                questions[sample_id] = _require_non_empty_string(
                    sample["question"],
                    f"sample {sample_id} question",
                )
    missing_ids = [sample_id for sample_id in sample_ids if sample_id not in questions]
    if missing_ids:
        raise ValueError(f"Selected IDs are missing from Train Parquet: {missing_ids}")
    return questions


def _load_corpus_documents(
    sample_ids: Sequence[str],
    corpus_path: Path,
) -> dict[str, tuple[dict[str, Any], ...]]:
    """从无标签JSONL读取所选样本的Context，并拒绝重复或缺失记录。"""
    requested_ids = set(sample_ids)
    documents_by_id: dict[str, tuple[dict[str, Any], ...]] = {}
    with corpus_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                raise ValueError(f"Blank corpus JSONL line at {line_number}.")
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"Corpus line {line_number} is not an object.")
            sample_id = record.get("sample_id")
            if sample_id not in requested_ids:
                continue
            if sample_id in documents_by_id:
                raise ValueError(f"Duplicate sample ID in corpus: {sample_id}")
            documents = record.get("documents")
            if not isinstance(documents, list) or not documents:
                raise ValueError(
                    f"Corpus sample {sample_id} must contain documents."
                )
            documents_by_id[sample_id] = tuple(documents)
    missing_ids = [
        sample_id for sample_id in sample_ids if sample_id not in documents_by_id
    ]
    if missing_ids:
        raise ValueError(f"Selected IDs are missing from Debug corpus: {missing_ids}")
    return documents_by_id


def _load_gold_after_generation(
    sample_ids: Sequence[str],
    train_paths: Sequence[Path],
) -> dict[str, FixedRAGGold]:
    """全部预测结束后才扫描Answer和Supporting Facts列。"""
    requested_ids = set(sample_ids)
    gold_by_id: dict[str, FixedRAGGold] = {}
    for parquet_path in train_paths:
        parquet_file = pq.ParquetFile(parquet_path)
        for batch in parquet_file.iter_batches(
            columns=["id", "answer", "supporting_facts"],
            batch_size=1024,
        ):
            for sample in batch.to_pylist():
                sample_id = sample["id"]
                if sample_id not in requested_ids:
                    continue
                if sample_id in gold_by_id:
                    raise ValueError(f"Duplicate sample ID in Parquet: {sample_id}")
                supporting_facts = sample["supporting_facts"]
                if not isinstance(supporting_facts, dict):
                    raise ValueError(
                        f"Sample {sample_id} has invalid Supporting Facts."
                    )
                titles = supporting_facts.get("title")
                sentence_ids = supporting_facts.get("sent_id")
                if not isinstance(titles, list) or not isinstance(sentence_ids, list):
                    raise ValueError(
                        f"Sample {sample_id} has invalid Supporting Fact lists."
                    )
                try:
                    evidence = tuple(zip(titles, sentence_ids, strict=True))
                except ValueError as error:
                    raise ValueError(
                        f"Sample {sample_id} has mismatched Supporting Facts."
                    ) from error
                gold_by_id[sample_id] = FixedRAGGold(sample["answer"], evidence)
    missing_ids = [sample_id for sample_id in sample_ids if sample_id not in gold_by_id]
    if missing_ids:
        raise ValueError(f"Selected IDs are missing from Train Parquet: {missing_ids}")
    return gold_by_id


def _atomic_write_jsonl(path: Path, records: Sequence[Mapping[str, object]]) -> int:
    """原子写入逐样本指标，失败时保留旧完整文件。"""
    if not records:
        raise ValueError("records must not be empty.")
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            for record in records:
                stream.write(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                        allow_nan=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                )
                stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
        return len(records)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    """原子写入汇总JSON，避免中断后留下半个文件。"""
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            json.dump(
                payload,
                stream,
                ensure_ascii=False,
                allow_nan=False,
                indent=2,
                sort_keys=True,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _git_state(project_root: Path) -> dict[str, object]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {"available": False, "commit": None, "dirty": None}
    return {"available": True, "commit": commit, "dirty": bool(status.strip())}


def _runtime_state() -> dict[str, object]:
    """记录进程真实可见设备，不把逻辑cuda:0误写成物理卡号。"""
    cuda_available = torch.cuda.is_available()
    visible_gpu_count = torch.cuda.device_count() if cuda_available else 0
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": cuda_available,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "visible_gpu_count": visible_gpu_count,
        "visible_gpu_names": [
            torch.cuda.get_device_name(index) for index in range(visible_gpu_count)
        ],
    }


def _metrics_records(
    evaluation: FixedRAGBatchEvaluation,
) -> list[dict[str, object]]:
    """保存逐样本分数和诊断，但不复制Gold答案或Supporting Facts。"""
    return [
        {
            "schema_version": 1,
            "method": "fixed_rag",
            **metrics.to_payload(),
            "diagnostics": {
                "reached_generation_limit": result.reached_generation_limit,
            },
        }
        for result, metrics in zip(
            evaluation.results,
            evaluation.sample_metrics,
            strict=True,
        )
    ]


def prepare_experiment(
    config_path: Path,
    *,
    project_root: Path = PROJECT_ROOT,
) -> PreparedFixedRAGExperiment:
    """完成无GPU、无Gold的配置与生成数据准备。"""
    project_root = project_root.resolve()
    config_path = config_path.resolve()
    config = _validate_run_config(_load_json_object(config_path))
    dataset_config = config["dataset"]
    retriever_config = config["retriever"]
    model_config = config["model"]
    generation_config = config["generation"]

    raw_manifest_path = _resolve_project_path(
        project_root,
        dataset_config["raw_manifest"],
    )
    split_manifest_path = _resolve_project_path(
        project_root,
        dataset_config["split_manifest"],
    )
    corpus_manifest_path = _resolve_project_path(
        project_root,
        dataset_config["corpus_manifest"],
    )
    raw_manifest = _load_json_object(raw_manifest_path)
    split_manifest = _load_json_object(split_manifest_path)
    corpus_manifest = _load_json_object(corpus_manifest_path)

    raw_hash = _file_sha256(raw_manifest_path)
    split_hash = _file_sha256(split_manifest_path)
    if raw_hash != split_manifest["source_manifest_sha256"]:
        raise ValueError("Raw Manifest SHA256 does not match Split Manifest.")
    sources = corpus_manifest["sources"]
    if sources["raw_manifest"] != dataset_config["raw_manifest"]:
        raise ValueError("Corpus Manifest references a different Raw Manifest.")
    if sources["split_manifest"] != dataset_config["split_manifest"]:
        raise ValueError("Corpus Manifest references a different Split Manifest.")
    if sources["raw_manifest_sha256"] != raw_hash:
        raise ValueError("Raw Manifest SHA256 does not match Corpus Manifest.")
    if sources["split_manifest_sha256"] != split_hash:
        raise ValueError("Split Manifest SHA256 does not match Corpus Manifest.")
    if corpus_manifest["corpus"].get("contains_gold_labels") is not False:
        raise ValueError("Debug corpus must declare contains_gold_labels=false.")
    if corpus_manifest["corpus"].get("contains_answer") is not False:
        raise ValueError("Debug corpus must declare contains_answer=false.")

    corpus_path = _resolve_project_path(
        project_root,
        corpus_manifest["output"]["path"],
    )
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Debug corpus does not exist: {corpus_path}")
    if corpus_path.stat().st_size != corpus_manifest["output"]["size_bytes"]:
        raise ValueError("Debug corpus size does not match its Manifest.")
    if _file_sha256(corpus_path) != corpus_manifest["output"]["sha256"]:
        raise ValueError("Debug corpus SHA256 does not match its Manifest.")

    debug_ids = split_manifest["splits"]["debug"]["ids"]
    sample_ids = _select_sample_ids(
        split_manifest,
        dataset_config["sample_count"],
    )
    train_paths = _validate_train_files(raw_manifest, project_root)
    questions = _load_questions(sample_ids, train_paths)
    documents_by_id = _load_corpus_documents(sample_ids, corpus_path)
    inputs = tuple(
        FixedRAGGenerationInput(
            sample_id,
            questions[sample_id],
            documents_by_id[sample_id],
        )
        for sample_id in sample_ids
    )
    baseline_config = FixedRAGConfig(
        top_k=retriever_config["top_k"],
        max_new_tokens=generation_config["max_new_tokens"],
        model_id=model_config["model_id"],
        model_revision=model_config["model_revision"],
        prompt_version=model_config["prompt_version"],
    )
    return PreparedFixedRAGExperiment(
        config=config,
        config_path=config_path,
        raw_manifest_path=raw_manifest_path,
        split_manifest_path=split_manifest_path,
        corpus_manifest_path=corpus_manifest_path,
        corpus_path=corpus_path,
        train_paths=train_paths,
        debug_split_size=len(debug_ids),
        inputs=inputs,
        baseline_config=baseline_config,
        output_dir=_resolve_project_path(project_root, config["output_dir"]),
    )


def preflight_experiment(
    config_path: Path,
    *,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, object]:
    """验证数据并运行BM25预览，不加载模型、不读Gold、不写输出。"""
    prepared = prepare_experiment(config_path, project_root=project_root)
    # 预检必须覆盖全部所选样本。只搜索第一题会让后续题目的损坏index_text
    # 直到真实GPU批次中途才暴露，既浪费算力，也可能留下不完整实验。
    previews = [
        BM25Index(item.documents).search(
            item.question,
            top_k=prepared.baseline_config.top_k,
        )
        for item in prepared.inputs
    ]
    first_input = prepared.inputs[0]
    candidate_counts = [len(item.documents) for item in prepared.inputs]
    retrieved_counts = [len(preview) for preview in previews]
    payload = {
        "run_name": prepared.config["run_name"],
        "sample_count": len(prepared.inputs),
        "debug_split_size": prepared.debug_split_size,
        "first_sample_id": first_input.sample_id,
        "last_sample_id": prepared.inputs[-1].sample_id,
        "train_file_count": len(prepared.train_paths),
        "candidate_document_count_min": min(candidate_counts),
        "candidate_document_count_max": max(candidate_counts),
        "retrieval_preview_count": len(previews),
        "retrieved_document_count_min": min(retrieved_counts),
        "retrieved_document_count_max": max(retrieved_counts),
        "first_preview_titles": [
            item["document"]["title"] for item in previews[0]
        ],
        "model": prepared.baseline_config.to_payload(),
        "config_sha256": _file_sha256(prepared.config_path),
        "raw_manifest_sha256": _file_sha256(prepared.raw_manifest_path),
        "split_manifest_sha256": _file_sha256(prepared.split_manifest_path),
        "corpus_manifest_sha256": _file_sha256(prepared.corpus_manifest_path),
        "corpus_sha256": _file_sha256(prepared.corpus_path),
        "output_dir": str(prepared.output_dir),
        "gold_loaded_before_generation": False,
    }
    for key, value in payload.items():
        print(f"{key}={value}")
    print("fixed_rag_debug_preflight=PASS")
    return payload


def run_experiment(
    config_path: Path,
    *,
    project_root: Path = PROJECT_ROOT,
    generator_factory: Callable[..., FixedRAGGenerator] | None = None,
) -> dict[str, object]:
    """运行固定批次，并在全部生成结束后连接Gold、评价和持久化。"""
    project_root = project_root.resolve()
    prepared = prepare_experiment(config_path, project_root=project_root)
    config = prepared.config
    baseline_config = prepared.baseline_config

    if generator_factory is None:
        generator_factory = QwenGenerator.from_pretrained
    generator = generator_factory(
        model_id=baseline_config.model_id,
        model_revision=baseline_config.model_revision,
    )
    results = run_fixed_rag_batch(
        prepared.inputs,
        generator,
        config=baseline_config,
    )

    # 这是Gold第一次进入运行流程；此时批次中最后一条预测也已经生成完成。
    sample_ids = [item.sample_id for item in prepared.inputs]
    gold_by_id = _load_gold_after_generation(sample_ids, prepared.train_paths)
    evaluation = evaluate_fixed_rag_batch(results, prepared.inputs, gold_by_id)

    output_dir = prepared.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    metrics_path = output_dir / "answer_retrieval_metrics.jsonl"
    summary_path = output_dir / "summary.json"
    write_fixed_rag_results_jsonl(predictions_path, evaluation.results)
    _atomic_write_jsonl(metrics_path, _metrics_records(evaluation))

    code_paths = [
        Path(__file__).resolve(),
        PROJECT_ROOT / "src/budgetrag/agents/qwen.py",
        PROJECT_ROOT / "src/budgetrag/baselines/fixed_rag.py",
        PROJECT_ROOT / "src/budgetrag/baselines/fixed_rag_batch.py",
        PROJECT_ROOT / "src/budgetrag/baselines/fixed_rag_jsonl.py",
        PROJECT_ROOT / "src/budgetrag/evaluation/answer_metrics.py",
        PROJECT_ROOT / "src/budgetrag/evaluation/retrieval_metrics.py",
        PROJECT_ROOT / "src/budgetrag/retrieval/bm25.py",
    ]
    git_state = _git_state(project_root)
    limitations = ["This is a development diagnostic, not an official Test result."]
    if len(prepared.inputs) < prepared.debug_split_size:
        limitations.append("Only the first fixed Debug samples are evaluated.")
    else:
        limitations.append("Only the fixed Debug split is evaluated.")
    if git_state["dirty"] is True:
        limitations.append(
            "A dirty Git state prevents release-grade experiment provenance."
        )
    elif git_state["available"] is False:
        limitations.append("Git provenance was unavailable for this run.")

    summary = evaluation.to_summary_payload()
    summary.update(
        {
            "run_name": config["run_name"],
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "status": config["status"],
            "experiment_config": config,
            "provenance": {
                "git": git_state,
                "runtime": _runtime_state(),
                "gold_loaded_only_after_generation": True,
                "config_sha256": _file_sha256(prepared.config_path),
                "raw_manifest_sha256": _file_sha256(prepared.raw_manifest_path),
                "split_manifest_sha256": _file_sha256(
                    prepared.split_manifest_path
                ),
                "corpus_manifest_sha256": _file_sha256(
                    prepared.corpus_manifest_path
                ),
                "corpus_sha256": _file_sha256(prepared.corpus_path),
                "code_sha256": {
                    str(path.relative_to(PROJECT_ROOT)): _file_sha256(path)
                    for path in code_paths
                },
            },
            "outputs": {
                "predictions": {
                    "path": str(predictions_path.relative_to(project_root)),
                    "size_bytes": predictions_path.stat().st_size,
                    "sha256": _file_sha256(predictions_path),
                },
                "answer_retrieval_metrics": {
                    "path": str(metrics_path.relative_to(project_root)),
                    "size_bytes": metrics_path.stat().st_size,
                    "sha256": _file_sha256(metrics_path),
                },
                "summary": {"path": str(summary_path.relative_to(project_root))},
            },
            "limitations": limitations,
        }
    )
    _atomic_write_json(summary_path, summary)

    for result, metrics in zip(
        evaluation.results,
        evaluation.sample_metrics,
        strict=True,
    ):
        print(
            f"sample_id={result.sample_id}; answer={result.predicted_answer!r}; "
            f"em={int(metrics.exact_match)}; f1={metrics.f1:.6f}; "
            f"doc_recall={metrics.document_recall:.6f}; "
            f"evidence_coverage={metrics.evidence_coverage:.6f}; "
            f"search_calls={result.search_call_count}; "
            f"tokens={result.total_token_count}; error={result.error_code}"
        )
    print(f"sample_count={evaluation.sample_count}")
    print(f"valid_prediction_count={evaluation.valid_prediction_count}")
    print(f"error_count={evaluation.error_count}")
    print(f"mean_answer_em={evaluation.mean_answer_em:.6f}")
    print(f"mean_answer_f1={evaluation.mean_answer_f1:.6f}")
    print(f"mean_document_recall={evaluation.mean_document_recall:.6f}")
    print(f"mean_evidence_coverage={evaluation.mean_evidence_coverage:.6f}")
    print(f"total_search_calls={evaluation.total_search_calls}")
    print(f"total_tokens={evaluation.total_tokens}")
    print(f"predictions_path={predictions_path}")
    print(f"answer_retrieval_metrics_path={metrics_path}")
    print(f"summary_path={summary_path}")
    print("fixed_rag_debug_batch=PASS")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the fixed HotpotQA Debug Fixed RAG diagnostic.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Fixed RAG Debug实验配置JSON路径。",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="只验证配置、Manifest、Corpus和BM25，不加载模型、不读Gold、不写输出。",
    )
    arguments = parser.parse_args()
    try:
        if arguments.validate_only:
            preflight_experiment(arguments.config)
        else:
            run_experiment(arguments.config)
    except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
        print(f"fixed_rag_debug_batch=FAIL: {error}", file=sys.stderr)
        raise SystemExit(1) from error
