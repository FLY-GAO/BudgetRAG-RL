"""在固定HotpotQA Debug前N条样本上运行可追溯的Direct Baseline。"""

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
from budgetrag.baselines.direct import (
    DIRECT_PROMPT_VERSION,
    DirectBaselineConfig,
    DirectGenerator,
)
from budgetrag.baselines.direct_batch import (
    DirectBatchEvaluation,
    DirectGenerationInput,
    evaluate_direct_batch,
    run_direct_batch,
)
from budgetrag.baselines.direct_jsonl import write_direct_results_jsonl


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = (
    PROJECT_ROOT / "configs/evaluation/direct_debug_first10_v1.json"
)


@dataclass(frozen=True, slots=True)
class PreparedDirectExperiment:
    """保存无GPU预检已经验证过的实验输入和来源路径。"""

    config: dict[str, Any]
    config_path: Path
    raw_manifest_path: Path
    split_manifest_path: Path
    train_paths: tuple[Path, ...]
    debug_split_size: int
    inputs: tuple[DirectGenerationInput, ...]
    gold_answers: Mapping[str, str]
    baseline_config: DirectBaselineConfig
    output_dir: Path


def _load_json_object(path: Path) -> dict[str, Any]:
    """读取顶层JSON对象；配置和Manifest都不接受数组等其他结构。"""
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _require_exact_fields(
    value: object,
    location: str,
    expected_fields: set[str],
) -> dict[str, Any]:
    """严格校验字段，防止配置拼写错误被静默忽略。"""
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
    """验证影响样本选择、生成行为和输出位置的完整实验配置。"""
    config = _require_exact_fields(
        value,
        "config",
        {
            "schema_version",
            "run_name",
            "status",
            "dataset",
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
            "split",
            "selection",
            "sample_count",
        },
    )
    _require_non_empty_string(
        dataset["raw_manifest"],
        "config.dataset.raw_manifest",
    )
    _require_non_empty_string(
        dataset["split_manifest"],
        "config.dataset.split_manifest",
    )
    if dataset["split"] != "debug" or dataset["selection"] != "first_n":
        raise ValueError(
            "config.dataset must select first_n samples from the debug split."
        )
    _require_positive_int(dataset["sample_count"], "config.dataset.sample_count")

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
    if model["prompt_version"] != DIRECT_PROMPT_VERSION:
        raise ValueError(
            f"config.model.prompt_version must be {DIRECT_PROMPT_VERSION}."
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
    # QwenGenerator当前固定贪心解码；若配置写成采样却仍走贪心，会造成假记录。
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
    """只允许仓库内相对路径，避免错误配置把输出写到仓库之外。"""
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
    """严格按固定Split Manifest顺序选择前N条，而不是依赖Parquet行顺序。"""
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


def _load_questions_and_gold(
    sample_ids: Sequence[str],
    raw_manifest: Mapping[str, Any],
    project_root: Path,
) -> tuple[list[DirectGenerationInput], dict[str, str], tuple[Path, ...]]:
    """一次扫描Parquet读取Question和Gold，并恢复成Split Manifest顺序。

    函数同时读取两者是为了减少磁盘扫描，但返回值把生成输入与Gold映射分开；
    后续``run_direct_batch``的类型边界保证Gold不可能进入模型Prompt。
    """
    requested_ids = set(sample_ids)
    raw_root = _resolve_project_path(
        project_root,
        raw_manifest["storage"]["raw_root"],
    )
    train_file_infos = raw_manifest["splits"]["train"]["files"]
    train_paths = [
        _resolve_project_path(raw_root, file_info["path"])
        for file_info in train_file_infos
    ]
    missing_paths = [path for path in train_paths if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(f"Missing Train Parquet files: {missing_paths}")

    # 在扫描样本前验证原始文件本身，避免“Manifest正确但本地文件被替换”。
    for index, (parquet_path, file_info) in enumerate(
        zip(train_paths, train_file_infos, strict=True)
    ):
        expected_size = _require_positive_int(
            file_info["size_bytes"],
            f"raw train file {index} size_bytes",
        )
        expected_sha256 = _require_non_empty_string(
            file_info["sha256"],
            f"raw train file {index} sha256",
        )
        if parquet_path.stat().st_size != expected_size:
            raise ValueError(f"Train Parquet size mismatch: {parquet_path}")
        if _file_sha256(parquet_path) != expected_sha256:
            raise ValueError(f"Train Parquet SHA256 mismatch: {parquet_path}")

    rows_by_id: dict[str, tuple[str, str]] = {}
    for parquet_path in train_paths:
        parquet_file = pq.ParquetFile(parquet_path)
        for batch in parquet_file.iter_batches(
            columns=["id", "question", "answer"],
            batch_size=1024,
        ):
            for sample in batch.to_pylist():
                sample_id = sample["id"]
                if sample_id not in requested_ids:
                    continue
                if sample_id in rows_by_id:
                    raise ValueError(f"Duplicate sample ID in Parquet: {sample_id}")
                question = _require_non_empty_string(
                    sample["question"],
                    f"sample {sample_id} question",
                )
                gold_answer = _require_non_empty_string(
                    sample["answer"],
                    f"sample {sample_id} Gold answer",
                )
                rows_by_id[sample_id] = (question, gold_answer)

    missing_ids = [sample_id for sample_id in sample_ids if sample_id not in rows_by_id]
    if missing_ids:
        raise ValueError(f"Selected IDs are missing from Train Parquet: {missing_ids}")
    inputs = [
        DirectGenerationInput(sample_id, rows_by_id[sample_id][0])
        for sample_id in sample_ids
    ]
    gold_answers = {
        sample_id: rows_by_id[sample_id][1] for sample_id in sample_ids
    }
    return inputs, gold_answers, tuple(train_paths)


def _atomic_write_jsonl(path: Path, records: Sequence[Mapping[str, object]]) -> int:
    """原子写入小型逐样本指标文件，失败时保留旧完整文件。"""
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
    """记录Commit与dirty状态；测试临时目录不是Git仓库时如实标记不可用。"""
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
    """记录当前进程实际可见的CUDA设备，而不是假设某张物理卡。"""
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


def _metrics_records(evaluation: DirectBatchEvaluation) -> list[dict[str, object]]:
    """保存逐样本分数但不复制Gold文本，Gold可由固定数据和ID重新连接。"""
    return [
        {
            "schema_version": 1,
            "method": "direct_llm",
            "sample_id": metrics.sample_id,
            "answer": {
                "exact_match": metrics.exact_match,
                "f1": metrics.f1,
                "precision": metrics.precision,
                "recall": metrics.recall,
            },
            "diagnostics": {
                # 达到上限不一定等于截断，因此只保存客观、可派生的事实。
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
) -> PreparedDirectExperiment:
    """完成全部无GPU前置检查，并返回可直接用于真实生成的输入。"""
    project_root = project_root.resolve()
    config_path = config_path.resolve()
    config = _validate_run_config(_load_json_object(config_path))
    dataset_config = config["dataset"]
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
    raw_manifest = _load_json_object(raw_manifest_path)
    split_manifest = _load_json_object(split_manifest_path)
    if _file_sha256(raw_manifest_path) != split_manifest["source_manifest_sha256"]:
        raise ValueError("Raw Manifest SHA256 does not match Split Manifest.")

    debug_ids = split_manifest["splits"]["debug"]["ids"]
    sample_ids = _select_sample_ids(
        split_manifest,
        dataset_config["sample_count"],
    )
    inputs, gold_answers, train_paths = _load_questions_and_gold(
        sample_ids,
        raw_manifest,
        project_root,
    )
    baseline_config = DirectBaselineConfig(
        max_new_tokens=generation_config["max_new_tokens"],
        model_id=model_config["model_id"],
        model_revision=model_config["model_revision"],
        prompt_version=model_config["prompt_version"],
    )
    return PreparedDirectExperiment(
        config=config,
        config_path=config_path,
        raw_manifest_path=raw_manifest_path,
        split_manifest_path=split_manifest_path,
        train_paths=train_paths,
        debug_split_size=len(debug_ids),
        inputs=tuple(inputs),
        gold_answers=gold_answers,
        baseline_config=baseline_config,
        output_dir=_resolve_project_path(project_root, config["output_dir"]),
    )


def preflight_experiment(
    config_path: Path,
    *,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, object]:
    """运行不加载模型、不创建输出目录的实验预检，并打印可复核摘要。"""
    prepared = prepare_experiment(config_path, project_root=project_root)
    payload = {
        "run_name": prepared.config["run_name"],
        "sample_count": len(prepared.inputs),
        "debug_split_size": prepared.debug_split_size,
        "first_sample_id": prepared.inputs[0].sample_id,
        "last_sample_id": prepared.inputs[-1].sample_id,
        "train_file_count": len(prepared.train_paths),
        "model": prepared.baseline_config.to_payload(),
        "config_sha256": _file_sha256(prepared.config_path),
        "raw_manifest_sha256": _file_sha256(prepared.raw_manifest_path),
        "split_manifest_sha256": _file_sha256(prepared.split_manifest_path),
        "output_dir": str(prepared.output_dir),
    }
    for key, value in payload.items():
        print(f"{key}={value}")
    print("direct_debug_preflight=PASS")
    return payload


def run_experiment(
    config_path: Path,
    *,
    project_root: Path = PROJECT_ROOT,
    generator_factory: Callable[..., DirectGenerator] | None = None,
) -> dict[str, object]:
    """运行固定Direct批次，持久化预测、逐样本指标和可追溯汇总。"""
    project_root = project_root.resolve()
    prepared = prepare_experiment(
        config_path,
        project_root=project_root,
    )
    config = prepared.config
    baseline_config = prepared.baseline_config

    if generator_factory is None:
        generator_factory = QwenGenerator.from_pretrained
    # 工厂只调用一次，因此整个批次共享同一份模型权重。
    generator = generator_factory(
        model_id=baseline_config.model_id,
        model_revision=baseline_config.model_revision,
    )
    results = run_direct_batch(
        prepared.inputs,
        generator,
        config=baseline_config,
    )
    # 模型生成全部结束后才连接Gold，评估信息不会进入任何Prompt。
    evaluation = evaluate_direct_batch(results, prepared.gold_answers)

    output_dir = prepared.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    metrics_path = output_dir / "answer_metrics.jsonl"
    summary_path = output_dir / "summary.json"
    write_direct_results_jsonl(predictions_path, evaluation.results)
    _atomic_write_jsonl(metrics_path, _metrics_records(evaluation))

    # 测试可把数据根目录替换成临时目录，但代码来源始终是当前仓库。
    code_paths = [
        Path(__file__).resolve(),
        PROJECT_ROOT / "src/budgetrag/agents/qwen.py",
        PROJECT_ROOT / "src/budgetrag/baselines/direct.py",
        PROJECT_ROOT / "src/budgetrag/baselines/direct_batch.py",
        PROJECT_ROOT / "src/budgetrag/baselines/direct_jsonl.py",
        PROJECT_ROOT / "src/budgetrag/evaluation/answer_metrics.py",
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
                "config_sha256": _file_sha256(prepared.config_path),
                "raw_manifest_sha256": _file_sha256(prepared.raw_manifest_path),
                "split_manifest_sha256": _file_sha256(
                    prepared.split_manifest_path
                ),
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
                "answer_metrics": {
                    "path": str(metrics_path.relative_to(project_root)),
                    "size_bytes": metrics_path.stat().st_size,
                    "sha256": _file_sha256(metrics_path),
                },
                "summary": {
                    "path": str(summary_path.relative_to(project_root)),
                },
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
            f"tokens={result.total_token_count}; error={result.error_code}"
        )
    print(f"sample_count={evaluation.sample_count}")
    print(f"valid_prediction_count={evaluation.valid_prediction_count}")
    print(f"error_count={evaluation.error_count}")
    print(f"mean_answer_em={evaluation.mean_answer_em:.6f}")
    print(f"mean_answer_f1={evaluation.mean_answer_f1:.6f}")
    print(f"total_tokens={evaluation.total_tokens}")
    print(f"mean_total_tokens={evaluation.mean_total_tokens:.6f}")
    print(f"predictions_path={predictions_path}")
    print(f"answer_metrics_path={metrics_path}")
    print(f"summary_path={summary_path}")
    print("direct_debug_batch=PASS")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the fixed HotpotQA Debug Direct LLM diagnostic.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Direct Debug实验配置JSON路径。",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="只验证配置、Manifest和Parquet样本，不加载模型或写输出。",
    )
    arguments = parser.parse_args()
    try:
        if arguments.validate_only:
            preflight_experiment(arguments.config)
        else:
            run_experiment(arguments.config)
    except (FileNotFoundError, TypeError, ValueError) as error:
        print(f"direct_debug_batch=FAIL: {error}", file=sys.stderr)
        raise SystemExit(1) from error
