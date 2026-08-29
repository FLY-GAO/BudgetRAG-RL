"""使用真实Canonical SFT数据验收流式加载与动态Padding连接。"""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import islice
from pathlib import Path

from transformers import AutoTokenizer

from budgetrag.training.sft_collator import SFTDataCollator
from budgetrag.training.sft_dataset import iter_tokenized_sft_dataset
from budgetrag.training.sft_schema import SFTSplit
from budgetrag.training.sft_tokenization import IGNORE_INDEX


DEFAULT_MANIFEST_PATH = Path(
    "data/manifests/sft_heuristic_gold_v1_train_first200_top3_4k.json"
)


def _sha256_file(path: Path) -> str:
    """分块计算文件哈希，避免把后续更大的训练集一次读进内存。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_smoke_settings(manifest_path: Path) -> tuple[Path, str, str, int, str]:
    """从已追踪Manifest读取本次Smoke Test需要的最小固定配置。"""
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    try:
        output = manifest["output"]
        construction = manifest["construction"]
        dataset_path = Path(output["path"])
        expected_sha256 = output["sha256"]
        model_id = construction["model_id"]
        model_revision = construction["model_revision"]
        max_length = construction["max_length"]
    except (KeyError, TypeError) as error:
        raise ValueError("SFT manifest is missing required smoke-test fields.") from error

    for field_name, value in (
        ("output.sha256", expected_sha256),
        ("construction.model_id", model_id),
        ("construction.model_revision", model_revision),
    ):
        if not isinstance(value, str) or not value:
            raise ValueError(f"manifest {field_name} must be a non-empty string.")
    if isinstance(max_length, bool) or not isinstance(max_length, int):
        raise TypeError("manifest construction.max_length must be an integer.")
    if max_length <= 0:
        raise ValueError("manifest construction.max_length must be positive.")
    return dataset_path, model_id, model_revision, max_length, expected_sha256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build one real dynamically padded SFT batch without a model."
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="SFT数据Manifest路径。",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="从流式加载器读取的Decision Example数量。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size <= 1:
        raise ValueError("batch_size must be greater than 1 for padding checks.")

    (
        dataset_path,
        model_id,
        model_revision,
        max_length,
        expected_sha256,
    ) = _load_smoke_settings(args.manifest_path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"SFT dataset does not exist: {dataset_path}")

    actual_sha256 = _sha256_file(dataset_path)
    if actual_sha256 != expected_sha256:
        raise RuntimeError(
            "SFT dataset SHA256 does not match its manifest: "
            f"expected {expected_sha256}, got {actual_sha256}."
        )

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=model_revision,
        local_files_only=True,
    )
    if tokenizer.padding_side != "right":
        raise RuntimeError(
            f"SFT v1 requires right padding, got {tokenizer.padding_side!r}."
        )
    pad_token_id = tokenizer.pad_token_id
    if isinstance(pad_token_id, bool) or not isinstance(pad_token_id, int):
        raise RuntimeError("Tokenizer must define one integer pad_token_id.")

    example_iterator = iter_tokenized_sft_dataset(
        dataset_path,
        tokenizer,
        expected_split=SFTSplit.TRAIN,
        max_length=max_length,
    )
    examples = tuple(islice(example_iterator, args.batch_size))
    if len(examples) != args.batch_size:
        raise RuntimeError(
            f"Requested {args.batch_size} examples, only loaded {len(examples)}."
        )

    original_lengths = [example.total_token_count for example in examples]
    if len(set(original_lengths)) == 1:
        raise RuntimeError(
            "Selected examples have equal lengths and cannot verify real padding."
        )
    original_supervised_counts = [
        sum(label != IGNORE_INDEX for label in example.labels)
        for example in examples
    ]

    collator = SFTDataCollator(pad_token_id=pad_token_id)
    batch = collator([example.to_model_features() for example in examples])
    batch_max_length = max(original_lengths)
    expected_shape = (args.batch_size, batch_max_length)
    if tuple(batch["input_ids"].shape) != expected_shape:
        raise RuntimeError("input_ids batch shape is incorrect.")
    if any(tuple(tensor.shape) != expected_shape for tensor in batch.values()):
        raise RuntimeError("Batch tensors do not have one shared shape.")

    # 逐样本检查原Token前缀和三个Padding字段，防止“形状正确但位置错误”。
    for row_index, example in enumerate(examples):
        length = example.total_token_count
        if batch["input_ids"][row_index, :length].tolist() != list(
            example.input_ids
        ):
            raise RuntimeError(f"input_ids prefix changed at row {row_index}.")
        if batch["attention_mask"][row_index].sum().item() != length:
            raise RuntimeError(f"attention_mask length is wrong at row {row_index}.")
        supervised_count = (
            batch["labels"][row_index] != IGNORE_INDEX
        ).sum().item()
        if supervised_count != original_supervised_counts[row_index]:
            raise RuntimeError(f"supervised token count changed at row {row_index}.")

        padding_length = batch_max_length - length
        if padding_length:
            if not batch["input_ids"][row_index, length:].eq(pad_token_id).all():
                raise RuntimeError(f"input padding is wrong at row {row_index}.")
            if not batch["attention_mask"][row_index, length:].eq(0).all():
                raise RuntimeError(f"attention padding is wrong at row {row_index}.")
            if not batch["labels"][row_index, length:].eq(IGNORE_INDEX).all():
                raise RuntimeError(f"label padding is wrong at row {row_index}.")

    print(f"manifest_path={args.manifest_path}")
    print(f"dataset_path={dataset_path}")
    print(f"dataset_sha256={actual_sha256}")
    print(f"model_id={model_id}")
    print(f"model_revision={model_revision}")
    print(f"tokenizer_class={type(tokenizer).__name__}")
    print(f"padding_side={tokenizer.padding_side}")
    print(f"pad_token_id={pad_token_id}")
    print(f"batch_size={args.batch_size}")
    print(f"sample_ids={[example.sample_id for example in examples]}")
    print(f"step_numbers={[example.step_number for example in examples]}")
    print(f"original_lengths={original_lengths}")
    print(f"supervised_token_counts={original_supervised_counts}")
    print(f"batch_shape={tuple(batch['input_ids'].shape)}")
    print(
        "padding_token_counts="
        f"{[batch_max_length - length for length in original_lengths]}"
    )
    print("model_loaded=False")
    print("gpu_used=False")
    print("sft_real_batch_smoke_test=PASS")


if __name__ == "__main__":
    main()
