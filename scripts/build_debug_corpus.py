"""从固定 HotpotQA Parquet 构建按题隔离的 Debug 检索语料。"""

import json
from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from budgetrag.retrieval.corpus import DocumentRecord, build_sample_documents


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_MANIFEST_PATH = (
    PROJECT_ROOT / "data/manifests/hotpotqa_distractor_1908d6af.json"
)
SPLIT_MANIFEST_PATH = (
    PROJECT_ROOT / "data/manifests/hotpotqa_distractor_splits_v1.json"
)
OUTPUT_PATH = PROJECT_ROOT / "data/processed/hotpotqa/debug_corpus_v1.jsonl"
OUTPUT_MANIFEST_PATH = (
    PROJECT_ROOT / "data/manifests/hotpotqa_debug_corpus_v1.json"
)


def _load_json(path: Path) -> dict[str, Any]:
    """读取 JSON 对象，并在顶层结构错误时尽早失败。"""
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _file_sha256(path: Path) -> str:
    """流式计算文件 SHA256，避免把 Parquet 或 JSONL 整体读入内存。"""
    digest = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_train_paths(raw_manifest: dict[str, Any]) -> list[Path]:
    """只根据来源 Manifest 解析 Train Parquet，拒绝缺失文件。"""
    raw_root = PROJECT_ROOT / raw_manifest["storage"]["raw_root"]
    paths = [
        raw_root / file_info["path"]
        for file_info in raw_manifest["splits"]["train"]["files"]
    ]
    missing_paths = [path for path in paths if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(f"Missing Train Parquet files: {missing_paths}")
    return paths


def _load_selected_samples(
    parquet_paths: Iterable[Path],
    selected_ids: set[str],
) -> dict[str, dict[str, Any]]:
    """分批扫描 Train Parquet，只保留目标 Debug 样本所需字段。

    这里不读取问题和答案，因为输出是 Retriever 语料而不是评估标签；构建
    阶段只额外读取 Supporting Facts，用于确认每条 Gold Evidence 都能映射
    到生成的句子 ID。
    """
    samples: dict[str, dict[str, Any]] = {}
    columns = ["id", "context", "supporting_facts"]
    for parquet_path in parquet_paths:
        parquet_file = pq.ParquetFile(parquet_path)
        for batch in parquet_file.iter_batches(columns=columns, batch_size=1024):
            for sample in batch.to_pylist():
                sample_id = sample["id"]
                if sample_id not in selected_ids:
                    continue
                if sample_id in samples:
                    raise ValueError(f"Duplicate selected sample ID: {sample_id}")
                samples[sample_id] = sample

    missing_ids = selected_ids - samples.keys()
    if missing_ids:
        preview = sorted(missing_ids)[:5]
        raise ValueError(f"Missing {len(missing_ids)} Debug IDs, first IDs: {preview}")
    return samples


def _build_evidence_lookup(
    documents: Iterable[DocumentRecord],
) -> dict[tuple[str, int], str]:
    """建立官方 ``(title, sent_id)`` 到内部 Evidence ID 的运行时映射。"""
    lookup: dict[tuple[str, int], str] = {}
    for document in documents:
        for sentence in document["sentences"]:
            coordinate = (document["title"], sentence["sent_id"])
            if coordinate in lookup:
                raise ValueError(f"Duplicate evidence coordinate: {coordinate}")
            lookup[coordinate] = sentence["evidence_id"]
    return lookup


def _gold_coordinates(sample: dict[str, Any]) -> list[tuple[str, int]]:
    """把 HotpotQA 并行 Supporting Fact 列表还原为证据坐标。"""
    supporting_facts = sample["supporting_facts"]
    return list(
        zip(
            supporting_facts["title"],
            supporting_facts["sent_id"],
            strict=True,
        )
    )


def _build_sample_record(
    sample: dict[str, Any],
) -> tuple[dict[str, Any], int]:
    """构建一条无答案泄漏的按题语料，并验证全部 Gold Evidence。"""
    context = sample["context"]
    documents = build_sample_documents(context["title"], context["sentences"])
    evidence_lookup = _build_evidence_lookup(documents)
    gold_coordinates = _gold_coordinates(sample)
    missing_gold = [
        coordinate
        for coordinate in gold_coordinates
        if coordinate not in evidence_lookup
    ]
    if missing_gold:
        raise ValueError(
            f"Sample {sample['id']} has unmapped Gold Evidence: {missing_gold}"
        )

    # 语料只保存检索所需内容；question、answer 和 Gold 标签继续留在原始数据中。
    return {
        "schema_version": 1,
        "sample_id": sample["id"],
        "documents": documents,
    }, len(gold_coordinates)


def main() -> None:
    """构建固定200条 Debug 语料及其可追溯 Manifest。"""
    raw_manifest = _load_json(RAW_MANIFEST_PATH)
    split_manifest = _load_json(SPLIT_MANIFEST_PATH)

    expected_raw_digest = split_manifest["source_manifest_sha256"]
    actual_raw_digest = _file_sha256(RAW_MANIFEST_PATH)
    if actual_raw_digest != expected_raw_digest:
        raise ValueError("Raw Manifest SHA256 does not match Split Manifest.")
    if raw_manifest["dataset"] != split_manifest["dataset"]:
        raise ValueError("Raw and Split Manifests describe different datasets.")

    debug_ids = split_manifest["splits"]["debug"]["ids"]
    expected_debug_size = split_manifest["algorithm"]["debug_size"]
    if len(debug_ids) != expected_debug_size or len(debug_ids) != len(set(debug_ids)):
        raise ValueError("Debug IDs must have the expected size and be unique.")

    samples_by_id = _load_selected_samples(
        _resolve_train_paths(raw_manifest),
        set(debug_ids),
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = OUTPUT_PATH.with_suffix(OUTPUT_PATH.suffix + ".tmp")
    document_occurrences = 0
    sentence_occurrences = 0
    gold_evidence_count = 0
    document_identities: dict[str, tuple[str, tuple[str, ...]]] = {}
    documents_per_sample: list[int] = []

    try:
        with temporary_output.open("w", encoding="utf-8", newline="\n") as file:
            # 使用 Split Manifest 中的固定 ID 顺序，保证 JSONL 可重复生成。
            for sample_id in debug_ids:
                sample_record, sample_gold_count = _build_sample_record(
                    samples_by_id[sample_id]
                )
                documents = sample_record["documents"]
                documents_per_sample.append(len(documents))
                document_occurrences += len(documents)
                gold_evidence_count += sample_gold_count

                for document in documents:
                    identity = (
                        document["title"],
                        tuple(sentence["text"] for sentence in document["sentences"]),
                    )
                    previous_identity = document_identities.setdefault(
                        document["doc_id"], identity
                    )
                    if previous_identity != identity:
                        raise ValueError(
                            f"Document ID collision detected: {document['doc_id']}"
                        )
                    sentence_occurrences += len(document["sentences"])

                file.write(
                    json.dumps(
                        sample_record,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                )
                file.write("\n")
        temporary_output.replace(OUTPUT_PATH)
    finally:
        temporary_output.unlink(missing_ok=True)

    output_digest = _file_sha256(OUTPUT_PATH)
    output_manifest = {
        "schema_version": 1,
        "corpus": {
            "name": "hotpotqa_distractor_debug_corpus_v1",
            "retrieval_scope": "per_sample_distractor_context",
            "retrieval_unit": "context_paragraph",
            "evidence_unit": "sentence",
            "contains_question": False,
            "contains_answer": False,
            "contains_gold_labels": False,
        },
        "id_scheme": {
            "doc_id": "hpqa:v1:<first 20 hex chars of versioned title+sentences SHA256>",
            "evidence_id": "<doc_id>:sent:<sent_id>",
        },
        "sources": {
            "raw_manifest": str(RAW_MANIFEST_PATH.relative_to(PROJECT_ROOT)),
            "raw_manifest_sha256": actual_raw_digest,
            "split_manifest": str(SPLIT_MANIFEST_PATH.relative_to(PROJECT_ROOT)),
            "split_manifest_sha256": _file_sha256(SPLIT_MANIFEST_PATH),
        },
        "output": {
            "path": str(OUTPUT_PATH.relative_to(PROJECT_ROOT)),
            "format": "jsonl",
            "size_bytes": OUTPUT_PATH.stat().st_size,
            "sha256": output_digest,
        },
        "statistics": {
            "sample_corpora": len(debug_ids),
            "document_occurrences": document_occurrences,
            "unique_doc_ids": len(document_identities),
            "sentence_occurrences": sentence_occurrences,
            "gold_evidence_count": gold_evidence_count,
            "mapped_gold_evidence_count": gold_evidence_count,
            "min_documents_per_sample": min(documents_per_sample),
            "max_documents_per_sample": max(documents_per_sample),
        },
    }
    OUTPUT_MANIFEST_PATH.write_text(
        json.dumps(output_manifest, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )

    print(f"sample_corpora={len(debug_ids)}")
    print(f"document_occurrences={document_occurrences}")
    print(f"unique_doc_ids={len(document_identities)}")
    print(f"sentence_occurrences={sentence_occurrences}")
    print(f"mapped_gold_evidence={gold_evidence_count}")
    print(f"output_sha256={output_digest}")
    print("debug_corpus_build=PASS")


if __name__ == "__main__":
    main()
