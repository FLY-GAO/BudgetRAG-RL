"""把Canonical SFT JSONL惰性展开为可交给训练器的Token样本。"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from budgetrag.training.sft_examples import (
    SFT_EXAMPLE_ID_PREFIX,
    expand_sft_decision_examples,
)
from budgetrag.training.sft_jsonl import iter_sft_trajectories_jsonl
from budgetrag.training.sft_schema import SFTSplit
from budgetrag.training.sft_tokenization import (
    ChatTemplateTokenizer,
    TokenizedSFTExample,
    tokenize_sft_decision_example,
)


class SFTDatasetExampleError(ValueError):
    """表示某条可信轨迹在Tokenize时发生带位置的错误。"""

    def __init__(
        self,
        path: Path,
        line_number: int,
        sample_id: str,
        step_number: int,
        reason: str,
    ) -> None:
        self.path = path
        self.line_number = line_number
        self.sample_id = sample_id
        self.step_number = step_number
        super().__init__(
            f"{path}:{line_number}: sample_id={sample_id}, "
            f"step={step_number}: {reason}"
        )


@dataclass(frozen=True, slots=True)
class TokenizedSFTDatasetExample:
    """训练Token及其回溯到JSONL轨迹所需的最小元数据。

    训练器主要消费``input_ids/attention_mask/labels``；其余字段不参与
    Loss，但能在异常、抽样检查或失败分析时定位到原始轨迹和具体Action。
    本对象不保留完整Trajectory，避免下游缓存Batch时重复占用大量内存。
    """

    line_number: int
    trajectory_id: str
    sample_id: str
    step_number: int
    trajectory_step_count: int
    tokenized: TokenizedSFTExample

    def __post_init__(self) -> None:
        for field_name in (
            "line_number",
            "step_number",
            "trajectory_step_count",
        ):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{field_name} must be a positive integer.")
        for field_name in ("trajectory_id", "sample_id"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{field_name} must be a non-empty string.")
        if self.step_number > self.trajectory_step_count:
            raise ValueError("step_number exceeds trajectory_step_count.")
        if not isinstance(self.tokenized, TokenizedSFTExample):
            raise TypeError("tokenized must be a TokenizedSFTExample.")
        expected_example_id = (
            f"{SFT_EXAMPLE_ID_PREFIX}{self.trajectory_id}:"
            f"step:{self.step_number}"
        )
        if self.tokenized.example_id != expected_example_id:
            raise ValueError(
                "tokenized.example_id does not match trajectory_id and "
                "step_number."
            )

    @property
    def example_id(self) -> str:
        """返回由父轨迹内容ID和动作位置确定的监督样本ID。"""
        return self.tokenized.example_id

    @property
    def input_ids(self) -> tuple[int, ...]:
        """返回模型输入Token。"""
        return self.tokenized.input_ids

    @property
    def attention_mask(self) -> tuple[int, ...]:
        """返回未Padding前全为1的Attention Mask。"""
        return self.tokenized.attention_mask

    @property
    def labels(self) -> tuple[int, ...]:
        """返回仅Assistant Action与EOS不为-100的监督标签。"""
        return self.tokenized.labels

    @property
    def total_token_count(self) -> int:
        """返回当前Decision Example的完整Token长度。"""
        return self.tokenized.total_token_count

    def to_model_features(self) -> dict[str, list[int]]:
        """生成训练Collator常用的可变长列表字段，并返回全新副本。

        Padding应该由后续Batch Collator动态完成，而不是在单条数据加载时
        固定到4K；这样短样本不会浪费大量显存。
        """
        return {
            "input_ids": list(self.input_ids),
            "attention_mask": list(self.attention_mask),
            "labels": list(self.labels),
        }


def iter_tokenized_sft_dataset(
    path: str | Path,
    tokenizer: ChatTemplateTokenizer,
    *,
    expected_split: SFTSplit,
    max_length: int,
) -> Iterator[TokenizedSFTDatasetExample]:
    """逐轨迹、逐Action产生Tokenized SFT训练样本。

    本函数有意返回Iterator而不是list：调用方请求下一项时才读取和处理
    对应JSONL行。轨迹文件仍由严格Reader负责Split、Schema、内容ID和重复
    检查；本层只组合展开与Tokenize，并为后两步错误补充行号和Action位置。
    """
    if not isinstance(path, (str, Path)):
        raise TypeError("path must be a string or Path.")
    if not isinstance(expected_split, SFTSplit):
        raise TypeError("expected_split must be an SFTSplit.")
    if isinstance(max_length, bool) or not isinstance(max_length, int):
        raise TypeError("max_length must be an integer.")
    if max_length <= 0:
        raise ValueError("max_length must be positive.")

    source = Path(path)
    trajectories = iter_sft_trajectories_jsonl(
        source,
        expected_split=expected_split,
    )
    for line_number, canonical in enumerate(trajectories, start=1):
        decision_examples = expand_sft_decision_examples(canonical)
        step_count = len(decision_examples)
        for decision in decision_examples:
            try:
                tokenized = tokenize_sft_decision_example(
                    decision,
                    tokenizer,
                    max_length=max_length,
                )
            except (TypeError, ValueError) as error:
                raise SFTDatasetExampleError(
                    source,
                    line_number,
                    canonical.source.sample_id,
                    decision.step_number,
                    str(error),
                ) from error
            yield TokenizedSFTDatasetExample(
                line_number=line_number,
                trajectory_id=canonical.trajectory_id,
                sample_id=canonical.source.sample_id,
                step_number=decision.step_number,
                trajectory_step_count=step_count,
                tokenized=tokenized,
            )
