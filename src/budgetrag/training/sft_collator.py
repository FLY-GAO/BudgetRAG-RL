"""把不等长SFT样本动态补齐为可训练的PyTorch Batch。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from budgetrag.training.sft_tokenization import IGNORE_INDEX


_MODEL_FEATURE_NAMES = ("input_ids", "attention_mask", "labels")


def _require_integer_sequence(
    value: object,
    *,
    feature_name: str,
    sample_index: int,
) -> tuple[int, ...]:
    """把一项模型字段收紧为非空整数序列，避免宽松类型进入训练。"""
    if not isinstance(value, (list, tuple)):
        raise TypeError(
            f"batch[{sample_index}]['{feature_name}'] must be a list or tuple."
        )
    if not value:
        raise ValueError(
            f"batch[{sample_index}]['{feature_name}'] must not be empty."
        )
    if any(isinstance(item, bool) or not isinstance(item, int) for item in value):
        raise TypeError(
            f"batch[{sample_index}]['{feature_name}'] must contain only integers."
        )
    return tuple(value)


@dataclass(frozen=True, slots=True)
class SFTDataCollator:
    """按当前Batch最大长度执行右侧动态Padding。

    输入是``TokenizedSFTDatasetExample.to_model_features()``产生的三个
    未Padding字段。右侧补齐能保持每条真实对话的Token位置不变：

    - ``input_ids``补Tokenizer的``pad_token_id``；
    - ``attention_mask``补0，使模型忽略Padding位置；
    - ``labels``补``-100``，使交叉熵不在Padding位置计算Loss。

    返回值只依赖PyTorch，不依赖Transformers Trainer，后续既可交给
    ``DataLoader``检查，也可直接作为Trainer的``data_collator``。
    """

    pad_token_id: int

    def __post_init__(self) -> None:
        if isinstance(self.pad_token_id, bool) or not isinstance(
            self.pad_token_id, int
        ):
            raise TypeError("pad_token_id must be an integer.")
        if self.pad_token_id < 0:
            raise ValueError("pad_token_id must be non-negative.")

    def __call__(
        self,
        batch: Sequence[Mapping[str, Sequence[int]]],
    ) -> dict[str, torch.Tensor]:
        """校验并补齐一批未Padding样本，返回三个``torch.long``张量。"""
        if not isinstance(batch, (list, tuple)):
            raise TypeError("batch must be a list or tuple of model features.")
        if not batch:
            raise ValueError("batch must not be empty.")

        normalized: list[dict[str, tuple[int, ...]]] = []
        for sample_index, features in enumerate(batch):
            if not isinstance(features, Mapping):
                raise TypeError(f"batch[{sample_index}] must be a mapping.")
            if set(features) != set(_MODEL_FEATURE_NAMES):
                raise ValueError(
                    f"batch[{sample_index}] must contain exactly "
                    f"{_MODEL_FEATURE_NAMES}."
                )

            sample = {
                feature_name: _require_integer_sequence(
                    features[feature_name],
                    feature_name=feature_name,
                    sample_index=sample_index,
                )
                for feature_name in _MODEL_FEATURE_NAMES
            }
            sequence_length = len(sample["input_ids"])
            if len(sample["attention_mask"]) != sequence_length:
                raise ValueError(
                    f"batch[{sample_index}] attention_mask length must match "
                    "input_ids."
                )
            if len(sample["labels"]) != sequence_length:
                raise ValueError(
                    f"batch[{sample_index}] labels length must match input_ids."
                )
            if any(mask != 1 for mask in sample["attention_mask"]):
                raise ValueError(
                    f"batch[{sample_index}] must be unpadded and use an all-one "
                    "attention_mask."
                )
            normalized.append(sample)

        max_length = max(len(sample["input_ids"]) for sample in normalized)
        padded_input_ids: list[list[int]] = []
        padded_attention_mask: list[list[int]] = []
        padded_labels: list[list[int]] = []

        for sample in normalized:
            padding_length = max_length - len(sample["input_ids"])
            # 只在右侧补齐，原始Prompt和Assistant监督位置均保持不变。
            padded_input_ids.append(
                list(sample["input_ids"])
                + [self.pad_token_id] * padding_length
            )
            padded_attention_mask.append(
                list(sample["attention_mask"]) + [0] * padding_length
            )
            padded_labels.append(
                list(sample["labels"]) + [IGNORE_INDEX] * padding_length
            )

        return {
            "input_ids": torch.tensor(padded_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(
                padded_attention_mask,
                dtype=torch.long,
            ),
            "labels": torch.tensor(padded_labels, dtype=torch.long),
        }
