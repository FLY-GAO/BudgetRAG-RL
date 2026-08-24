from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from budgetrag.datasets.splits import create_split_ids


REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_MANIFEST = Path("data/manifests/hotpotqa_distractor_1908d6af.json")
OUTPUT_MANIFEST = Path("data/manifests/hotpotqa_distractor_splits_v1.json")
SPLIT_NAMESPACE = "budgetrag-rl/hotpotqa-distractor/split-v1"
DEBUG_SIZE = 200
VALIDATION_SIZE = 5_000

Record = tuple[str, str, str]


def load_json(path: Path) -> dict[str, Any]:
    """从磁盘读取一个 UTF-8 编码的 JSON 对象。"""
    return json.loads(path.read_text(encoding="utf-8"))


def read_split_records(
    source_manifest: dict[str, Any],
    official_split: str,
) -> list[Record]:
    """根据原始 Manifest 定位 Parquet，并仅读取划分所需字段。

    返回 ``(样本 ID, 问题类型, 难度)`` 三元组。只读取这三列可以避免把
    问题正文和全部 Context 加载进内存，降低划分脚本的资源消耗。
    """
    raw_root = REPO_ROOT / source_manifest["storage"]["raw_root"]
    file_paths = [
        str(raw_root / file_record["path"])
        for file_record in source_manifest["splits"][official_split]["files"]
    ]
    table = pq.read_table(file_paths, columns=["id", "type", "level"])
    return list(
        zip(
            table["id"].to_pylist(),
            table["type"].to_pylist(),
            table["level"].to_pylist(),
            strict=True,
        )
    )


def hash_id_list(sample_ids: list[str]) -> str:
    """计算规范化 ID 清单的摘要，用较小成本检测划分是否漂移。"""
    # 先按字典序排序，再将每个 UTF-8 ID 独占一行，使摘要不受行顺序影响。
    canonical_text = "".join(f"{sample_id}\n" for sample_id in sorted(sample_ids))
    return sha256(canonical_text.encode("utf-8")).hexdigest()


def summarize_split(
    sample_ids: list[str],
    metadata_by_id: dict[str, tuple[str, str]],
) -> dict[str, Any]:
    """汇总一个 Split 的数量、ID 摘要、问题类型和难度分布。

    Manifest 只保存可复现元数据，不复制完整问答样本，因此可以安全纳入
    Git，同时仍能检测数据划分是否发生非预期变化。
    """
    type_counts = Counter(metadata_by_id[sample_id][0] for sample_id in sample_ids)
    level_counts = Counter(metadata_by_id[sample_id][1] for sample_id in sample_ids)
    return {
        "num_rows": len(sample_ids),
        "ids_sha256": hash_id_list(sample_ids),
        "type_counts": dict(sorted(type_counts.items())),
        "level_counts": dict(sorted(level_counts.items())),
    }


def main() -> None:
    """读取真实 ID、生成固定四分法，并写出可追踪 Split Manifest。"""
    source_manifest_path = REPO_ROOT / SOURCE_MANIFEST
    output_manifest_path = REPO_ROOT / OUTPUT_MANIFEST
    source_manifest = load_json(source_manifest_path)

    train_records = read_split_records(source_manifest, "train")
    official_validation_records = read_split_records(source_manifest, "validation")
    train_ids = [sample_id for sample_id, _, _ in train_records]
    official_validation_ids = [
        sample_id for sample_id, _, _ in official_validation_records
    ]

    split_ids = create_split_ids(
        train_ids,
        official_validation_ids,
        namespace=SPLIT_NAMESPACE,
        debug_size=DEBUG_SIZE,
        validation_size=VALIDATION_SIZE,
    )
    metadata_by_id = {
        sample_id: (question_type, level)
        for sample_id, question_type, level in (
            train_records + official_validation_records
        )
    }

    source_split_by_project_split = {
        "debug": "train",
        "train": "train",
        "validation": "train",
        "test": "validation",
    }
    definitions = {
        "debug": "first 200 official-train IDs in SHA256 rank",
        "train": "official train excluding project debug and validation",
        "validation": "next 5000 official-train IDs in SHA256 rank",
        "test": "all official validation IDs",
    }

    split_records: dict[str, dict[str, Any]] = {}
    for split_name, ids in split_ids.items():
        split_record = summarize_split(ids, metadata_by_id)
        split_record["source_split"] = source_split_by_project_split[split_name]
        split_record["definition"] = definitions[split_name]

        # 只显式保存需要“切出去”的 Debug 和内部 Validation ID。项目 Train
        # 是它们在官方 Train 中的补集，Test 则是完整官方 Validation；这样
        # 可以完整还原四组划分，同时避免在 Git 中重复保存近十万个 ID。
        if split_name in {"debug", "validation"}:
            split_record["ids"] = sorted(ids)
        split_records[split_name] = split_record

    output_manifest = {
        "schema_version": 1,
        "source_manifest": SOURCE_MANIFEST.as_posix(),
        "source_manifest_sha256": sha256(source_manifest_path.read_bytes()).hexdigest(),
        "dataset": source_manifest["dataset"],
        "algorithm": {
            "name": "sha256_rank",
            "namespace": SPLIT_NAMESPACE,
            "ranking_input": "{namespace}:{sample_id}",
            "id_digest": "SHA256 of lexicographically sorted UTF-8 IDs, one per line",
            "debug_size": DEBUG_SIZE,
            "validation_size": VALIDATION_SIZE,
        },
        "splits": split_records,
    }

    output_manifest_path.write_text(
        json.dumps(output_manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"output={output_manifest_path}")
    for split_name, ids in split_ids.items():
        print(f"{split_name}_rows={len(ids)}")
    print("split_manifest_generation=PASS")


if __name__ == "__main__":
    main()
