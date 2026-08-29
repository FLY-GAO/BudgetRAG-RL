"""按固定顺序抽查启发式SFT轨迹的题型边界。

这个脚本只做离线诊断：先用原问题执行BM25，再在检索结束后使用
Supporting Facts判断证据是否已经充分。Gold答案和Gold证据不会进入Query或索引。
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from budgetrag.evaluation.retrieval_metrics import retrieval_scores
from budgetrag.retrieval.bm25 import BM25Index
from budgetrag.retrieval.corpus import build_sample_documents


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_MANIFEST_PATH = PROJECT_ROOT / "data/manifests/hotpotqa_distractor_1908d6af.json"
SPLIT_MANIFEST_PATH = PROJECT_ROOT / "data/manifests/hotpotqa_distractor_splits_v1.json"


def _load_json(path: Path) -> dict[str, Any]:
    """读取顶层必须为对象的JSON文件。"""
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _resolve_train_paths(raw_manifest: dict[str, Any]) -> list[Path]:
    """根据固定来源Manifest定位官方Train Parquet。"""
    raw_root = PROJECT_ROOT / raw_manifest["storage"]["raw_root"]
    paths = [
        raw_root / file_info["path"]
        for file_info in raw_manifest["splits"]["train"]["files"]
    ]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Train Parquet files: {missing}")
    return paths


def _ranked_project_train_metadata(
    parquet_paths: list[Path],
    split_manifest: dict[str, Any],
) -> list[tuple[str, str, str]]:
    """重建项目Train的固定SHA256顺序，并核对划分边界。"""
    table = pq.read_table(
        [str(path) for path in parquet_paths],
        columns=["id", "type", "level"],
    )
    records = list(
        zip(
            table["id"].to_pylist(),
            table["type"].to_pylist(),
            table["level"].to_pylist(),
            strict=True,
        )
    )
    algorithm = split_manifest["algorithm"]
    namespace = algorithm["namespace"]
    ranked = sorted(
        records,
        key=lambda record: (
            sha256(f"{namespace}:{record[0]}".encode("utf-8")).digest(),
            record[0],
        ),
    )
    debug_size = algorithm["debug_size"]
    validation_size = algorithm["validation_size"]
    validation_end = debug_size + validation_size

    # Manifest显式保存Debug和Internal Validation ID；这里交叉核对，避免
    # 审计脚本因划分规则漂移而把非Train样本误当成训练候选。
    actual_debug = {sample_id for sample_id, _, _ in ranked[:debug_size]}
    actual_validation = {
        sample_id for sample_id, _, _ in ranked[debug_size:validation_end]
    }
    if actual_debug != set(split_manifest["splits"]["debug"]["ids"]):
        raise ValueError("Reconstructed Debug IDs do not match Split Manifest.")
    if actual_validation != set(split_manifest["splits"]["validation"]["ids"]):
        raise ValueError("Reconstructed Validation IDs do not match Split Manifest.")

    project_train = ranked[validation_end:]
    if len(project_train) != split_manifest["splits"]["train"]["num_rows"]:
        raise ValueError("Reconstructed Train size does not match Split Manifest.")
    return project_train


def _load_samples(
    parquet_paths: list[Path],
    selected_ids: set[str],
) -> dict[str, dict[str, Any]]:
    """扫描Parquet，只保留本轮候选样本的完整字段。"""
    samples: dict[str, dict[str, Any]] = {}
    columns = [
        "id",
        "question",
        "answer",
        "type",
        "level",
        "supporting_facts",
        "context",
    ]
    for parquet_path in parquet_paths:
        parquet_file = pq.ParquetFile(parquet_path)
        for batch in parquet_file.iter_batches(columns=columns, batch_size=1024):
            for sample in batch.to_pylist():
                sample_id = sample["id"]
                if sample_id in selected_ids:
                    samples[sample_id] = sample
    missing = selected_ids - samples.keys()
    if missing:
        raise ValueError(f"Missing selected samples: {sorted(missing)}")
    return samples


def _audit_sample(sample: dict[str, Any], top_k: int) -> dict[str, Any]:
    """执行原问题检索，并在检索结束后计算Gold证据覆盖。"""
    context = sample["context"]
    documents = build_sample_documents(context["title"], context["sentences"])
    results = BM25Index(documents).search(sample["question"], top_k=top_k)
    gold_evidence = list(
        zip(
            sample["supporting_facts"]["title"],
            sample["supporting_facts"]["sent_id"],
            strict=True,
        )
    )
    scores = retrieval_scores(
        [result["document"] for result in results],
        gold_evidence,
    )
    return {
        "sample_id": sample["id"],
        "type": sample["type"],
        "level": sample["level"],
        "question": sample["question"],
        "gold_answer": sample["answer"],
        "gold_evidence": [list(item) for item in gold_evidence],
        "all_gold_evidence_covered": scores.all_gold_evidence_covered,
        "document_recall": scores.document_recall,
        "evidence_coverage": scores.evidence_coverage,
        "ranking": [
            {
                "rank": result["rank"],
                "title": result["document"]["title"],
                "score": round(result["score"], 6),
            }
            for result in results
        ],
    }


def main() -> None:
    """输出两类会推翻“按题型固定搜索次数”的边界样本。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-limit", type=int, default=100)
    parser.add_argument("--examples-per-boundary", type=int, default=2)
    args = parser.parse_args()
    if args.top_k <= 0 or args.candidate_limit <= 0:
        parser.error("--top-k and --candidate-limit must be positive")
    if args.examples_per_boundary <= 0:
        parser.error("--examples-per-boundary must be positive")

    raw_manifest = _load_json(RAW_MANIFEST_PATH)
    split_manifest = _load_json(SPLIT_MANIFEST_PATH)
    parquet_paths = _resolve_train_paths(raw_manifest)
    ranked_train = _ranked_project_train_metadata(parquet_paths, split_manifest)

    candidate_metadata: list[tuple[str, str, str]] = []
    type_counts = {"bridge": 0, "comparison": 0}
    for record in ranked_train:
        question_type = record[1]
        if question_type not in type_counts:
            continue
        if type_counts[question_type] >= args.candidate_limit:
            continue
        candidate_metadata.append(record)
        type_counts[question_type] += 1
        if all(count == args.candidate_limit for count in type_counts.values()):
            break

    samples = _load_samples(
        parquet_paths,
        {sample_id for sample_id, _, _ in candidate_metadata},
    )
    audited = [
        _audit_sample(samples[sample_id], args.top_k)
        for sample_id, _, _ in candidate_metadata
    ]

    comparison_insufficient = [
        item
        for item in audited
        if item["type"] == "comparison" and not item["all_gold_evidence_covered"]
    ][: args.examples_per_boundary]
    bridge_sufficient = [
        item
        for item in audited
        if item["type"] == "bridge" and item["all_gold_evidence_covered"]
    ][: args.examples_per_boundary]
    output = {
        "top_k": args.top_k,
        "candidate_limit_per_type": args.candidate_limit,
        "project_train_rows": len(ranked_train),
        "audited_rows": len(audited),
        "comparison_insufficient_count_in_candidates": sum(
            item["type"] == "comparison"
            and not item["all_gold_evidence_covered"]
            for item in audited
        ),
        "bridge_sufficient_count_in_candidates": sum(
            item["type"] == "bridge" and item["all_gold_evidence_covered"]
            for item in audited
        ),
        "comparison_insufficient_examples": comparison_insufficient,
        "bridge_sufficient_examples": bridge_sufficient,
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))
    if len(comparison_insufficient) < args.examples_per_boundary:
        raise RuntimeError("Not enough Comparison-insufficient boundary examples.")
    if len(bridge_sufficient) < args.examples_per_boundary:
        raise RuntimeError("Not enough Bridge-sufficient boundary examples.")
    print("heuristic_boundary_audit=PASS")


if __name__ == "__main__":
    main()
