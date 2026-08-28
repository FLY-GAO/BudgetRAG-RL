"""预检固定HotpotQA Debug前N条Fixed 2-Step实验。"""

import argparse
import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from budgetrag.agents.qwen import QwenGenerator
from budgetrag.baselines.fixed_2step import (
    FIXED_2STEP_ANSWER_PROMPT_VERSION,
    FIXED_2STEP_QUERY_PROMPT_VERSION,
    Fixed2Generator,
    Fixed2StepConfig,
    render_fixed_2step_query_messages,
)
from budgetrag.baselines.fixed_2step_batch import (
    Fixed2StepBatchEvaluation,
    Fixed2StepGenerationInput,
    Fixed2StepGold,
    evaluate_fixed_2step_batch,
    run_fixed_2step_batch,
)
from budgetrag.baselines.fixed_2step_jsonl import (
    iter_fixed_2step_results_jsonl,
    write_fixed_2step_results_jsonl,
)
from budgetrag.environment.actions import SearchAction
from budgetrag.environment.observation import build_search_observation
from budgetrag.retrieval.bm25 import BM25Index

# Fixed RAG已经验收了同一批Debug数据的Manifest/Parquet/Corpus读取规则。
# 这里复用这些无模型、无Gold辅助函数，避免两套数据校验逻辑悄悄漂移。
if __package__:
    from scripts import run_fixed_rag_debug_baseline as _data_support
else:
    import run_fixed_rag_debug_baseline as _data_support


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = (
    PROJECT_ROOT / "configs/evaluation/fixed_2step_debug_first10_v1.json"
)

# 保留模块级名字便于故障注入测试；实现继续复用已经验收的原子文件写入器。
_atomic_write_jsonl = _data_support._atomic_write_jsonl
_atomic_write_json = _data_support._atomic_write_json


@dataclass(frozen=True, slots=True)
class PreparedFixed2StepExperiment:
    """保存无GPU预检后的可信生成输入；对象中故意不存在Gold。"""

    config: dict[str, Any]
    config_path: Path
    raw_manifest_path: Path
    split_manifest_path: Path
    corpus_manifest_path: Path
    corpus_path: Path
    train_paths: tuple[Path, ...]
    debug_split_size: int
    inputs: tuple[Fixed2StepGenerationInput, ...]
    baseline_config: Fixed2StepConfig
    output_dir: Path


def _validate_run_config(value: object) -> dict[str, Any]:
    """严格固定两阶段Query、Prompt、生成上限和数据选择配置。"""
    config = _data_support._require_exact_fields(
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
    _data_support._require_non_empty_string(config["run_name"], "config.run_name")
    if config["status"] != "development_diagnostic":
        raise ValueError("config.status must be development_diagnostic.")

    dataset = _data_support._require_exact_fields(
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
        _data_support._require_non_empty_string(
            dataset[field_name],
            f"config.dataset.{field_name}",
        )
    if dataset["split"] != "debug" or dataset["selection"] != "first_n":
        raise ValueError(
            "config.dataset must select first_n samples from the debug split."
        )
    _data_support._require_positive_int(
        dataset["sample_count"],
        "config.dataset.sample_count",
    )

    retriever = _data_support._require_exact_fields(
        config["retriever"],
        "config.retriever",
        {
            "name",
            "first_query_strategy",
            "second_query_strategy",
            "top_k",
            "fixed_search_calls",
        },
    )
    if retriever["name"] != "bm25":
        raise ValueError("config.retriever.name must be bm25.")
    if retriever["first_query_strategy"] != "original_question":
        raise ValueError(
            "config.retriever.first_query_strategy must be original_question."
        )
    if retriever["second_query_strategy"] != "model_generated":
        raise ValueError(
            "config.retriever.second_query_strategy must be model_generated."
        )
    _data_support._require_positive_int(
        retriever["top_k"],
        "config.retriever.top_k",
    )
    if retriever["fixed_search_calls"] != 2:
        raise ValueError("config.retriever.fixed_search_calls must be 2.")

    model = _data_support._require_exact_fields(
        config["model"],
        "config.model",
        {
            "model_id",
            "model_revision",
            "query_prompt_version",
            "answer_prompt_version",
        },
    )
    _data_support._require_non_empty_string(
        model["model_id"],
        "config.model.model_id",
    )
    _data_support._require_non_empty_string(
        model["model_revision"],
        "config.model.model_revision",
    )
    if model["query_prompt_version"] != FIXED_2STEP_QUERY_PROMPT_VERSION:
        raise ValueError(
            "config.model.query_prompt_version must be "
            f"{FIXED_2STEP_QUERY_PROMPT_VERSION}."
        )
    if model["answer_prompt_version"] != FIXED_2STEP_ANSWER_PROMPT_VERSION:
        raise ValueError(
            "config.model.answer_prompt_version must be "
            f"{FIXED_2STEP_ANSWER_PROMPT_VERSION}."
        )

    generation = _data_support._require_exact_fields(
        config["generation"],
        "config.generation",
        {"query_max_new_tokens", "answer_max_new_tokens", "do_sample"},
    )
    for field_name in ("query_max_new_tokens", "answer_max_new_tokens"):
        _data_support._require_positive_int(
            generation[field_name],
            f"config.generation.{field_name}",
        )
    if generation["do_sample"] is not False:
        raise ValueError("config.generation.do_sample must be false.")
    _data_support._require_non_empty_string(
        config["output_dir"],
        "config.output_dir",
    )
    return config


def prepare_experiment(
    config_path: Path,
    *,
    project_root: Path = PROJECT_ROOT,
) -> PreparedFixed2StepExperiment:
    """核验数据来源并按固定Split顺序准备无Gold批量输入。"""
    project_root = project_root.resolve()
    config_path = config_path.resolve()
    config = _validate_run_config(_data_support._load_json_object(config_path))
    dataset_config = config["dataset"]
    retriever_config = config["retriever"]
    model_config = config["model"]
    generation_config = config["generation"]

    raw_manifest_path = _data_support._resolve_project_path(
        project_root,
        dataset_config["raw_manifest"],
    )
    split_manifest_path = _data_support._resolve_project_path(
        project_root,
        dataset_config["split_manifest"],
    )
    corpus_manifest_path = _data_support._resolve_project_path(
        project_root,
        dataset_config["corpus_manifest"],
    )
    raw_manifest = _data_support._load_json_object(raw_manifest_path)
    split_manifest = _data_support._load_json_object(split_manifest_path)
    corpus_manifest = _data_support._load_json_object(corpus_manifest_path)

    raw_hash = _data_support._file_sha256(raw_manifest_path)
    split_hash = _data_support._file_sha256(split_manifest_path)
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

    corpus_path = _data_support._resolve_project_path(
        project_root,
        corpus_manifest["output"]["path"],
    )
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Debug corpus does not exist: {corpus_path}")
    if corpus_path.stat().st_size != corpus_manifest["output"]["size_bytes"]:
        raise ValueError("Debug corpus size does not match its Manifest.")
    if (
        _data_support._file_sha256(corpus_path)
        != corpus_manifest["output"]["sha256"]
    ):
        raise ValueError("Debug corpus SHA256 does not match its Manifest.")

    debug_ids = split_manifest["splits"]["debug"]["ids"]
    sample_ids = _data_support._select_sample_ids(
        split_manifest,
        dataset_config["sample_count"],
    )
    train_paths = _data_support._validate_train_files(raw_manifest, project_root)
    questions = _data_support._load_questions(sample_ids, train_paths)
    documents_by_id = _data_support._load_corpus_documents(
        sample_ids,
        corpus_path,
    )
    inputs = tuple(
        Fixed2StepGenerationInput(
            sample_id,
            questions[sample_id],
            documents_by_id[sample_id],
        )
        for sample_id in sample_ids
    )
    baseline_config = Fixed2StepConfig(
        top_k=retriever_config["top_k"],
        query_max_new_tokens=generation_config["query_max_new_tokens"],
        answer_max_new_tokens=generation_config["answer_max_new_tokens"],
        model_id=model_config["model_id"],
        model_revision=model_config["model_revision"],
        query_prompt_version=model_config["query_prompt_version"],
        answer_prompt_version=model_config["answer_prompt_version"],
    )
    return PreparedFixed2StepExperiment(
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
        output_dir=_data_support._resolve_project_path(
            project_root,
            config["output_dir"],
        ),
    )


def preflight_experiment(
    config_path: Path,
    *,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, object]:
    """逐题验证第一次BM25和Query Prompt，不加载模型、Gold或写输出。"""
    prepared = prepare_experiment(config_path, project_root=project_root)
    previews = []
    query_message_roles = []
    for item in prepared.inputs:
        first_results = BM25Index(item.documents).search(
            item.question,
            top_k=prepared.baseline_config.top_k,
        )
        first_observation = build_search_observation(
            SearchAction(item.question),
            first_results,
        )
        messages = render_fixed_2step_query_messages(
            item.question,
            first_observation,
        )
        roles = [message["role"] for message in messages]
        if roles != ["system", "user"]:
            raise ValueError("Fixed 2-Step query messages must be system/user.")
        previews.append(first_results)
        query_message_roles.append(roles)

    candidate_counts = [len(item.documents) for item in prepared.inputs]
    retrieved_counts = [len(preview) for preview in previews]
    payload = {
        "run_name": prepared.config["run_name"],
        "sample_count": len(prepared.inputs),
        "debug_split_size": prepared.debug_split_size,
        "first_sample_id": prepared.inputs[0].sample_id,
        "last_sample_id": prepared.inputs[-1].sample_id,
        "train_file_count": len(prepared.train_paths),
        "candidate_document_count_min": min(candidate_counts),
        "candidate_document_count_max": max(candidate_counts),
        "first_search_preview_count": len(previews),
        "query_prompt_preview_count": len(query_message_roles),
        "retrieved_document_count_min": min(retrieved_counts),
        "retrieved_document_count_max": max(retrieved_counts),
        "first_preview_titles": [
            item["document"]["title"] for item in previews[0]
        ],
        "first_query_message_roles": query_message_roles[0],
        "model": prepared.baseline_config.to_payload(),
        "config_sha256": _data_support._file_sha256(prepared.config_path),
        "raw_manifest_sha256": _data_support._file_sha256(
            prepared.raw_manifest_path
        ),
        "split_manifest_sha256": _data_support._file_sha256(
            prepared.split_manifest_path
        ),
        "corpus_manifest_sha256": _data_support._file_sha256(
            prepared.corpus_manifest_path
        ),
        "corpus_sha256": _data_support._file_sha256(prepared.corpus_path),
        "output_dir": str(prepared.output_dir),
        "gold_loaded_before_generation": False,
        "model_loaded": False,
        "output_written": False,
    }
    for key, value in payload.items():
        print(f"{key}={value}")
    print("fixed_2step_debug_preflight=PASS")
    return payload


def _load_gold_after_generation(
    sample_ids: Sequence[str],
    train_paths: Sequence[Path],
) -> dict[str, Fixed2StepGold]:
    """全部预测结束后才读取Gold，并转换成Fixed 2-Step评价对象。"""
    fixed_rag_gold = _data_support._load_gold_after_generation(
        sample_ids,
        train_paths,
    )
    return {
        sample_id: Fixed2StepGold(gold.answer, gold.evidence)
        for sample_id, gold in fixed_rag_gold.items()
    }


def _metrics_records(
    evaluation: Fixed2StepBatchEvaluation,
) -> list[dict[str, object]]:
    """保存逐样本效果与行为诊断，不复制Gold、Prompt或原始模型文本。"""
    return [
        {
            "schema_version": 1,
            "method": "fixed_2step_rag",
            **metrics.to_payload(),
            "diagnostics": {
                "is_valid_prediction": result.is_valid,
                "error_code": (
                    result.error_code.value
                    if result.error_code is not None
                    else None
                ),
                "search_calls": result.search_call_count,
                "duplicate_query": result.is_duplicate_query,
                "retrieved_documents": result.retrieved_document_count,
                "unique_documents": result.unique_document_count,
                "duplicate_documents": result.duplicate_document_count,
                "total_tokens": result.total_token_count,
            },
        }
        for result, metrics in zip(
            evaluation.generation.results,
            evaluation.sample_metrics,
            strict=True,
        )
    ]


def _build_summary(
    prepared: PreparedFixed2StepExperiment,
    evaluation: Fixed2StepBatchEvaluation,
    *,
    project_root: Path,
    predictions_path: Path,
    metrics_path: Path,
    summary_path: Path,
) -> dict[str, object]:
    """组合效果、成本和可追溯来源；三个输出路径均指向最终目录。"""
    code_paths = [
        Path(__file__).resolve(),
        PROJECT_ROOT / "src/budgetrag/agents/qwen.py",
        PROJECT_ROOT / "src/budgetrag/baselines/fixed_2step.py",
        PROJECT_ROOT / "src/budgetrag/baselines/fixed_2step_batch.py",
        PROJECT_ROOT / "src/budgetrag/baselines/fixed_2step_jsonl.py",
        PROJECT_ROOT / "src/budgetrag/evaluation/answer_metrics.py",
        PROJECT_ROOT / "src/budgetrag/evaluation/retrieval_metrics.py",
        PROJECT_ROOT / "src/budgetrag/retrieval/bm25.py",
    ]
    git_state = _data_support._git_state(project_root)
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
            "run_name": prepared.config["run_name"],
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "status": prepared.config["status"],
            "experiment_config": prepared.config,
            "provenance": {
                "git": git_state,
                "runtime": _data_support._runtime_state(),
                "gold_loaded_only_after_generation": True,
                "config_sha256": _data_support._file_sha256(
                    prepared.config_path
                ),
                "raw_manifest_sha256": _data_support._file_sha256(
                    prepared.raw_manifest_path
                ),
                "split_manifest_sha256": _data_support._file_sha256(
                    prepared.split_manifest_path
                ),
                "corpus_manifest_sha256": _data_support._file_sha256(
                    prepared.corpus_manifest_path
                ),
                "corpus_sha256": _data_support._file_sha256(
                    prepared.corpus_path
                ),
                "code_sha256": {
                    str(path.relative_to(PROJECT_ROOT)): (
                        _data_support._file_sha256(path)
                    )
                    for path in code_paths
                },
            },
            "outputs": {
                "predictions": {
                    "path": str(predictions_path.relative_to(project_root)),
                    "size_bytes": predictions_path.stat().st_size,
                    "sha256": _data_support._file_sha256(predictions_path),
                },
                "answer_retrieval_metrics": {
                    "path": str(metrics_path.relative_to(project_root)),
                    "size_bytes": metrics_path.stat().st_size,
                    "sha256": _data_support._file_sha256(metrics_path),
                },
                "summary": {
                    "path": str(summary_path.relative_to(project_root)),
                },
            },
            "limitations": limitations,
        }
    )
    return summary


def _publish_outputs(
    prepared: PreparedFixed2StepExperiment,
    evaluation: Fixed2StepBatchEvaluation,
    *,
    project_root: Path,
) -> dict[str, object]:
    """在隐藏临时目录写完三类文件，再一次发布整个实验目录。"""
    output_dir = prepared.output_dir
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    temporary_dir: Path | None = Path(
        tempfile.mkdtemp(
            dir=output_dir.parent,
            prefix=f".{output_dir.name}.",
        )
    )
    try:
        temporary_predictions = temporary_dir / "predictions.jsonl"
        temporary_metrics = temporary_dir / "answer_retrieval_metrics.jsonl"
        temporary_summary = temporary_dir / "summary.json"
        write_fixed_2step_results_jsonl(
            temporary_predictions,
            evaluation.generation.results,
        )
        restored_results = tuple(
            iter_fixed_2step_results_jsonl(temporary_predictions)
        )
        if restored_results != evaluation.generation.results:
            raise RuntimeError("strict Fixed 2-Step prediction reload failed.")
        _atomic_write_jsonl(
            temporary_metrics,
            _metrics_records(evaluation),
        )

        # Summary记录最终可见路径，但大小/哈希读取临时文件的相同内容。
        final_predictions = output_dir / temporary_predictions.name
        final_metrics = output_dir / temporary_metrics.name
        final_summary = output_dir / temporary_summary.name
        summary = _build_summary(
            prepared,
            evaluation,
            project_root=project_root,
            predictions_path=temporary_predictions,
            metrics_path=temporary_metrics,
            summary_path=final_summary,
        )
        summary["outputs"]["predictions"]["path"] = str(
            final_predictions.relative_to(project_root)
        )
        summary["outputs"]["answer_retrieval_metrics"]["path"] = str(
            final_metrics.relative_to(project_root)
        )
        _atomic_write_json(temporary_summary, summary)

        # 临时目录与最终目录同属一个父目录，避免跨文件系统移动失去原子性。
        os.replace(temporary_dir, output_dir)
        temporary_dir = None
        return summary
    finally:
        if temporary_dir is not None and temporary_dir.exists():
            shutil.rmtree(temporary_dir)


def run_experiment(
    config_path: Path,
    *,
    project_root: Path = PROJECT_ROOT,
    generator_factory: Callable[..., Fixed2Generator] | None = None,
) -> dict[str, object]:
    """执行无Gold批量生成，随后连接Gold、评价并事务式发布输出。"""
    project_root = project_root.resolve()
    prepared = prepare_experiment(config_path, project_root=project_root)
    if prepared.output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists: {prepared.output_dir}"
        )

    if generator_factory is None:
        generator_factory = QwenGenerator.from_pretrained
    generator = generator_factory(
        model_id=prepared.baseline_config.model_id,
        model_revision=prepared.baseline_config.model_revision,
    )
    generation = run_fixed_2step_batch(
        prepared.inputs,
        generator,
        config=prepared.baseline_config,
    )

    # 这是Gold第一次进入流程；最后一条样本的模型调用已经结束。
    sample_ids = [item.sample_id for item in prepared.inputs]
    gold_by_id = _load_gold_after_generation(sample_ids, prepared.train_paths)
    evaluation = evaluate_fixed_2step_batch(
        generation,
        prepared.inputs,
        gold_by_id,
    )
    summary = _publish_outputs(
        prepared,
        evaluation,
        project_root=project_root,
    )

    for result, metrics in zip(
        evaluation.generation.results,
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
    print(
        "total_search_calls="
        f"{evaluation.generation.total_search_calls}"
    )
    print(f"total_tokens={evaluation.generation.total_tokens}")
    print(f"output_dir={prepared.output_dir}")
    print("fixed_2step_debug_batch=PASS")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preflight the fixed HotpotQA Debug Fixed 2-Step batch.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Fixed 2-Step Debug实验配置JSON路径。",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="验证配置、数据、第一次BM25和Query Prompt，不运行模型。",
    )
    arguments = parser.parse_args()
    try:
        if arguments.validate_only:
            preflight_experiment(arguments.config)
        else:
            run_experiment(arguments.config)
    except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
        print(f"fixed_2step_debug_batch=FAIL: {error}", file=sys.stderr)
        raise SystemExit(1) from error
