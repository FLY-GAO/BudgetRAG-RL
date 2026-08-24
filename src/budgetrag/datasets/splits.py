from collections.abc import Iterable
from hashlib import sha256


def _validate_ids(name: str, sample_ids: Iterable[str]) -> list[str]:
    """将任意 ID 迭代器转为列表，并提前拒绝空值或重复 ID。"""
    ids = list(sample_ids)
    if any(not isinstance(sample_id, str) or not sample_id for sample_id in ids):
        raise ValueError(f"{name} IDs must be non-empty strings.")
    if len(ids) != len(set(ids)):
        raise ValueError(f"{name} IDs must be unique.")
    return ids


def create_split_ids(
    official_train_ids: Iterable[str],
    official_validation_ids: Iterable[str],
    *,
    namespace: str,
    debug_size: int,
    validation_size: int,
) -> dict[str, list[str]]:
    """把官方 Train/Validation ID 确定性地划分为项目四个 Split。

    官方 Train 经稳定哈希排序后，依次切出 Debug、内部 Validation 和
    项目 Train；官方 Validation 完整保留为项目 Test。返回的四组 ID
    两两互斥，且结果不依赖 Parquet 分片顺序或输入迭代顺序。
    """
    train_ids = _validate_ids("Official train", official_train_ids)
    test_ids = _validate_ids("Official validation", official_validation_ids)

    if not namespace:
        raise ValueError("namespace must be a non-empty string.")
    if debug_size < 0 or validation_size < 0:
        raise ValueError("Split sizes must be non-negative.")
    if debug_size + validation_size > len(train_ids):
        raise ValueError("Debug and validation sizes exceed official train size.")
    if set(train_ids) & set(test_ids):
        raise ValueError("Official train and validation IDs must not overlap.")

    # 使用固定命名空间和样本 ID 的哈希排序，避免划分受到 Parquet 分片
    # 顺序或调用方输入顺序的影响；sample_id 是极端哈希碰撞时的稳定后备键。
    ranked_train_ids = sorted(
        train_ids,
        key=lambda sample_id: (
            sha256(f"{namespace}:{sample_id}".encode("utf-8")).digest(),
            sample_id,
        ),
    )
    validation_end = debug_size + validation_size

    return {
        "debug": ranked_train_ids[:debug_size],
        "train": ranked_train_ids[validation_end:],
        "validation": ranked_train_ids[debug_size:validation_end],
        "test": sorted(test_ids),
    }
