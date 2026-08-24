"""在固定200条Debug样本上评估原问题BM25检索基线。"""

import argparse
import json
import subprocess
from collections.abc import Iterable
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from statistics import fmean, median
from time import perf_counter
from typing import Any

import pyarrow.parquet as pq

from budgetrag.evaluation.retrieval_metrics import retrieval_scores
from budgetrag.retrieval.bm25 import BM25Index


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = (
    PROJECT_ROOT / "configs/retriever/bm25_debug_original_question_v1.json"
)


def _load_json(path: Path) -> dict[str, Any]:
    """读取顶层为对象的JSON文件。"""
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _file_sha256(path: Path) -> str:
    """流式计算文件SHA256，用于记录输入、代码和结果来源。"""
    digest = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_corpus_records(
    corpus_path: Path,
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """逐行读取按题JSONL，并保持文件中的固定样本顺序。"""
    sample_ids: list[str] = []
    records: dict[str, dict[str, Any]] = {}
    with corpus_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                raise ValueError(f"Blank JSONL line at {line_number}.")
            record = json.loads(line)
            sample_id = record["sample_id"]
            if sample_id in records:
                raise ValueError(f"Duplicate corpus sample ID: {sample_id}")
            sample_ids.append(sample_id)
            records[sample_id] = record
    if not records:
        raise ValueError("Corpus JSONL must not be empty.")
    return sample_ids, records


def _load_evaluation_inputs(
    parquet_paths: Iterable[Path],
    selected_ids: set[str],
) -> dict[str, dict[str, Any]]:
    """分批读取原始问题和Gold，按sample_id连接无标签Retriever语料。"""
    samples: dict[str, dict[str, Any]] = {}
    columns = ["id", "question", "supporting_facts"]
    for parquet_path in parquet_paths:
        parquet_file = pq.ParquetFile(parquet_path)
        for batch in parquet_file.iter_batches(columns=columns, batch_size=1024):
            for sample in batch.to_pylist():
                sample_id = sample["id"]
                if sample_id not in selected_ids:
                    continue
                if sample_id in samples:
                    raise ValueError(f"Duplicate evaluation sample ID: {sample_id}")
                samples[sample_id] = sample

    missing_ids = selected_ids - samples.keys()
    if missing_ids:
        raise ValueError(
            f"Missing {len(missing_ids)} evaluation samples: "
            f"{sorted(missing_ids)[:5]}"
        )
    return samples


def _gold_coordinates(sample: dict[str, Any]) -> list[tuple[str, int]]:
    """将HotpotQA并行Supporting Fact字段恢复为坐标列表。"""
    supporting_facts = sample["supporting_facts"]
    return list(
        zip(
            supporting_facts["title"],
            supporting_facts["sent_id"],
            strict=True,
        )
    )


def _percentile(values: list[float], quantile: float) -> float:
    """使用线性插值计算百分位，避免引入额外统计依赖。"""
    if not values:
        raise ValueError("values must not be empty.")
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(ordered) - 1)
    fraction = position - lower_index
    return ordered[lower_index] + (
        ordered[upper_index] - ordered[lower_index]
    ) * fraction


def _git_state() -> dict[str, Any]:
    """记录当前Commit和脏工作区状态，区分开发诊断与正式实验。"""
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return {"commit": commit, "dirty": bool(status.strip())}


def _validate_config(config: dict[str, Any]) -> tuple[list[int], float, float]:
    """验证会改变评估口径的核心配置。"""
    if config.get("query_source") != "hotpotqa_original_question":
        raise ValueError("query_source must be hotpotqa_original_question.")
    top_ks = config["top_ks"]
    if (
        not isinstance(top_ks, list)
        or not top_ks
        or any(isinstance(k, bool) or not isinstance(k, int) or k <= 0 for k in top_ks)
        or top_ks != sorted(set(top_ks))
    ):
        raise ValueError("top_ks must be sorted unique positive integers.")
    k1 = config["bm25"]["k1"]
    b = config["bm25"]["b"]
    if not isinstance(k1, (int, float)) or isinstance(k1, bool) or k1 <= 0:
        raise ValueError("bm25.k1 must be a positive number.")
    if (
        not isinstance(b, (int, float))
        or isinstance(b, bool)
        or not 0 <= b <= 1
    ):
        raise ValueError("bm25.b must be between zero and one.")
    oracle_top_ks = config["diagnostics"]["oracle_gold_title_top_ks"]
    if (
        not isinstance(oracle_top_ks, list)
        or not oracle_top_ks
        or any(
            isinstance(k, bool) or not isinstance(k, int) or k <= 0
            for k in oracle_top_ks
        )
        or oracle_top_ks != sorted(set(oracle_top_ks))
    ):
        raise ValueError(
            "diagnostics.oracle_gold_title_top_ks must be sorted unique "
            "positive integers."
        )
    return top_ks, float(k1), float(b)


def _deterministic_result_digest(records: list[dict[str, Any]]) -> str:
    """对排除耗时后的排名与指标计算摘要，用于跨运行复核。"""
    deterministic_records = [
        {
            "sample_id": record["sample_id"],
            "ranking": record["ranking"],
            "metrics_by_k": record["metrics_by_k"],
            "gold_title_query_ranks": record["gold_title_query_ranks"],
        }
        for record in records
    ]
    payload = json.dumps(
        deterministic_records,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return sha256(payload).hexdigest()


def main(config_path: Path) -> None:
    """运行200条Debug BM25评估并保存逐样本与汇总结果。"""
    config = _load_json(config_path)
    top_ks, k1, b = _validate_config(config)
    corpus_manifest_path = PROJECT_ROOT / config["corpus_manifest"]
    corpus_manifest = _load_json(corpus_manifest_path)
    corpus_path = PROJECT_ROOT / corpus_manifest["output"]["path"]
    if _file_sha256(corpus_path) != corpus_manifest["output"]["sha256"]:
        raise ValueError("Corpus JSONL SHA256 does not match its Manifest.")
    if corpus_path.stat().st_size != corpus_manifest["output"]["size_bytes"]:
        raise ValueError("Corpus JSONL size does not match its Manifest.")

    sample_ids, corpus_records = _load_corpus_records(corpus_path)
    raw_manifest_path = PROJECT_ROOT / corpus_manifest["sources"]["raw_manifest"]
    if (
        _file_sha256(raw_manifest_path)
        != corpus_manifest["sources"]["raw_manifest_sha256"]
    ):
        raise ValueError("Raw Manifest SHA256 does not match Corpus Manifest.")
    raw_manifest = _load_json(raw_manifest_path)
    split_manifest_path = (
        PROJECT_ROOT / corpus_manifest["sources"]["split_manifest"]
    )
    if (
        _file_sha256(split_manifest_path)
        != corpus_manifest["sources"]["split_manifest_sha256"]
    ):
        raise ValueError("Split Manifest SHA256 does not match Corpus Manifest.")
    split_manifest = _load_json(split_manifest_path)
    if sample_ids != split_manifest["splits"]["debug"]["ids"]:
        raise ValueError("Corpus sample order does not match Debug Split Manifest.")
    if len(sample_ids) != corpus_manifest["statistics"]["sample_corpora"]:
        raise ValueError("Corpus sample count does not match Corpus Manifest.")
    raw_root = PROJECT_ROOT / raw_manifest["storage"]["raw_root"]
    train_paths = [
        raw_root / file_info["path"]
        for file_info in raw_manifest["splits"]["train"]["files"]
    ]
    missing_paths = [path for path in train_paths if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(f"Missing Train Parquet files: {missing_paths}")
    evaluation_inputs = _load_evaluation_inputs(train_paths, set(sample_ids))

    per_sample_records: list[dict[str, Any]] = []
    index_build_times_ms: list[float] = []
    search_times_ms: list[float] = []
    candidate_counts: list[int] = []
    upper_bound_coverages: list[float] = []
    gold_title_query_ranks: list[int] = []
    max_top_k = max(top_ks)

    for sample_id in sample_ids:
        documents = corpus_records[sample_id]["documents"]
        sample = evaluation_inputs[sample_id]
        question = sample["question"]
        gold_evidence = _gold_coordinates(sample)
        upper_bound_scores = retrieval_scores(documents, gold_evidence)
        if not upper_bound_scores.all_gold_evidence_covered:
            raise ValueError(
                f"Sample {sample_id} cannot cover all Gold Evidence even with "
                "all candidate documents."
            )

        started = perf_counter()
        index = BM25Index(documents, k1=k1, b=b)
        index_build_ms = (perf_counter() - started) * 1000
        started = perf_counter()
        # 候选池最多10篇，保存完整排名便于定位Top-K之外的Gold文档；正式
        # 指标仍严格只取配置中的K前缀，不会因保存更多诊断信息而改变口径。
        ranking = index.search(question, top_k=len(documents))
        search_ms = (perf_counter() - started) * 1000

        rank_by_title = {
            result["document"]["title"]: result["rank"] for result in ranking
        }
        gold_titles = sorted({title for title, _ in gold_evidence})
        sample_gold_title_query_ranks: list[dict[str, Any]] = []
        for gold_title in gold_titles:
            oracle_ranking = index.search(gold_title, top_k=len(documents))
            oracle_rank = next(
                result["rank"]
                for result in oracle_ranking
                if result["document"]["title"] == gold_title
            )
            sample_gold_title_query_ranks.append(
                {"title": gold_title, "rank": oracle_rank}
            )
            gold_title_query_ranks.append(oracle_rank)

        metrics_by_k: dict[str, dict[str, Any]] = {}
        for top_k in top_ks:
            retrieved_documents = [
                result["document"] for result in ranking[:top_k]
            ]
            scores = retrieval_scores(retrieved_documents, gold_evidence)
            metrics_by_k[str(top_k)] = {
                "effective_k": len(retrieved_documents),
                "document_recall": scores.document_recall,
                "evidence_coverage": scores.evidence_coverage,
                "all_gold_documents_retrieved": (
                    scores.all_gold_documents_retrieved
                ),
                "all_gold_evidence_covered": scores.all_gold_evidence_covered,
            }

        per_sample_records.append(
            {
                "sample_id": sample_id,
                "query": question,
                "candidate_document_count": len(documents),
                "gold_evidence": [
                    {"title": title, "sent_id": sent_id}
                    for title, sent_id in gold_evidence
                ],
                "gold_document_ranks": [
                    {"title": title, "rank": rank_by_title[title]}
                    for title in gold_titles
                ],
                "gold_title_query_ranks": sample_gold_title_query_ranks,
                "index_build_ms": index_build_ms,
                "search_ms": search_ms,
                "ranking": [
                    {
                        "rank": result["rank"],
                        "score": result["score"],
                        "doc_id": result["document"]["doc_id"],
                        "title": result["document"]["title"],
                    }
                    for result in ranking
                ],
                "metrics_by_k": metrics_by_k,
            }
        )
        index_build_times_ms.append(index_build_ms)
        search_times_ms.append(search_ms)
        candidate_counts.append(len(documents))
        upper_bound_coverages.append(upper_bound_scores.evidence_coverage)

    aggregate_by_k: dict[str, dict[str, float]] = {}
    for top_k in top_ks:
        key = str(top_k)
        sample_metrics = [record["metrics_by_k"][key] for record in per_sample_records]
        aggregate_by_k[key] = {
            "mean_document_recall": fmean(
                metric["document_recall"] for metric in sample_metrics
            ),
            "mean_evidence_coverage": fmean(
                metric["evidence_coverage"] for metric in sample_metrics
            ),
            "all_gold_documents_rate": fmean(
                metric["all_gold_documents_retrieved"] for metric in sample_metrics
            ),
            "all_gold_evidence_rate": fmean(
                metric["all_gold_evidence_covered"] for metric in sample_metrics
            ),
        }

    oracle_top_ks = config["diagnostics"]["oracle_gold_title_top_ks"]
    oracle_gold_title_success = {
        str(top_k): fmean(rank <= top_k for rank in gold_title_query_ranks)
        for top_k in oracle_top_ks
    }

    output_dir = PROJECT_ROOT / config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    per_sample_path = output_dir / "per_sample.jsonl"
    misses_path = output_dir / f"misses_at_{max_top_k}.jsonl"
    summary_path = output_dir / "summary.json"
    temporary_per_sample = per_sample_path.with_suffix(".jsonl.tmp")
    try:
        with temporary_per_sample.open("w", encoding="utf-8", newline="\n") as file:
            for record in per_sample_records:
                file.write(
                    json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                )
                file.write("\n")
        temporary_per_sample.replace(per_sample_path)
    finally:
        temporary_per_sample.unlink(missing_ok=True)

    misses_at_max_k = [
        record
        for record in per_sample_records
        if not record["metrics_by_k"][str(max_top_k)][
            "all_gold_evidence_covered"
        ]
    ]
    temporary_misses = misses_path.with_suffix(".jsonl.tmp")
    try:
        with temporary_misses.open("w", encoding="utf-8", newline="\n") as file:
            for record in misses_at_max_k:
                file.write(
                    json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                )
                file.write("\n")
        temporary_misses.replace(misses_path)
    finally:
        temporary_misses.unlink(missing_ok=True)

    code_paths = [
        Path(__file__).resolve(),
        PROJECT_ROOT / "src/budgetrag/retrieval/bm25.py",
        PROJECT_ROOT / "src/budgetrag/evaluation/retrieval_metrics.py",
    ]
    git_state = _git_state()
    limitations = [
        "Per-sample HotpotQA Distractor candidate pools, not FullWiki retrieval.",
        "Original questions are used directly; no Agent query rewriting.",
        "Latency is a local development measurement and varies across runs.",
    ]
    if git_state["dirty"]:
        limitations.append(
            "Git dirty state means this is not yet a release-grade experiment snapshot."
        )
    summary = {
        "schema_version": 1,
        "run_name": config["run_name"],
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": "development_diagnostic",
        "config": config,
        "provenance": {
            "git": git_state,
            "config_sha256": _file_sha256(config_path),
            "corpus_manifest_sha256": _file_sha256(corpus_manifest_path),
            "corpus_sha256": _file_sha256(corpus_path),
            "code_sha256": {
                str(path.relative_to(PROJECT_ROOT)): _file_sha256(path)
                for path in code_paths
            },
        },
        "statistics": {
            "sample_count": len(per_sample_records),
            "retrieval_upper_bound_evidence_coverage": fmean(
                upper_bound_coverages
            ),
            "misses_at_max_k": len(misses_at_max_k),
            "oracle_gold_title_queries": {
                "query_count": len(gold_title_query_ranks),
                "success_rate_by_k": oracle_gold_title_success,
            },
            "candidate_documents": {
                "min": min(candidate_counts),
                "max": max(candidate_counts),
                "mean": fmean(candidate_counts),
            },
            "index_build_ms": {
                "mean": fmean(index_build_times_ms),
                "p50": median(index_build_times_ms),
                "p90": _percentile(index_build_times_ms, 0.9),
            },
            "search_ms": {
                "mean": fmean(search_times_ms),
                "p50": median(search_times_ms),
                "p90": _percentile(search_times_ms, 0.9),
            },
        },
        "metrics_by_k": aggregate_by_k,
        "deterministic_result_sha256": _deterministic_result_digest(
            per_sample_records
        ),
        "outputs": {
            "per_sample": {
                "path": str(per_sample_path.relative_to(PROJECT_ROOT)),
                "size_bytes": per_sample_path.stat().st_size,
                "sha256": _file_sha256(per_sample_path),
            },
            "misses_at_max_k": {
                "path": str(misses_path.relative_to(PROJECT_ROOT)),
                "size_bytes": misses_path.stat().st_size,
                "sha256": _file_sha256(misses_path),
            },
            "summary": {"path": str(summary_path.relative_to(PROJECT_ROOT))},
        },
        "limitations": limitations,
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    print(f"sample_count={len(per_sample_records)}")
    for top_k in top_ks:
        metrics = aggregate_by_k[str(top_k)]
        print(
            f"top_k={top_k}; "
            f"document_recall={metrics['mean_document_recall']:.6f}; "
            f"evidence_coverage={metrics['mean_evidence_coverage']:.6f}; "
            f"all_gold_evidence_rate={metrics['all_gold_evidence_rate']:.6f}"
        )
    print(f"search_p50_ms={median(search_times_ms):.6f}")
    print(f"search_p90_ms={_percentile(search_times_ms, 0.9):.6f}")
    print(
        "retrieval_upper_bound_evidence_coverage="
        f"{fmean(upper_bound_coverages):.6f}"
    )
    print(f"misses_at_{max_top_k}={len(misses_at_max_k)}")
    for top_k in oracle_top_ks:
        print(
            f"oracle_gold_title_success_at_{top_k}="
            f"{oracle_gold_title_success[str(top_k)]:.6f}"
        )
    print(
        "deterministic_result_sha256="
        f"{summary['deterministic_result_sha256']}"
    )
    print("debug_retriever_evaluation=PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Retriever评估配置JSON路径。",
    )
    arguments = parser.parse_args()
    main(arguments.config.resolve())
