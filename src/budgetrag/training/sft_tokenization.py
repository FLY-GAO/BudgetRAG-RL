"""使用模型Chat Template构造Assistant-only Loss的SFT Token序列。"""

from dataclasses import dataclass
from typing import Protocol

from budgetrag.training.sft_examples import SFTDecisionExample


IGNORE_INDEX = -100


class SFTSequenceTooLongError(ValueError):
    """一条完整SFT样本超过配置上限，允许上层作为数据拒绝统计。"""


class ChatTemplateTokenizer(Protocol):
    """本模块实际依赖的最小Tokenizer接口。"""

    eos_token_id: int | None

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        return_dict: bool,
    ) -> object: ...


def _require_token_ids(value: object, location: str) -> list[int]:
    """拒绝BatchEncoding、嵌套Batch和宽松布尔值，只接收单条Token序列。"""
    if not isinstance(value, list):
        raise TypeError(f"{location} must be a list of token IDs.")
    if any(isinstance(token_id, bool) or not isinstance(token_id, int) for token_id in value):
        raise TypeError(f"{location} must contain only integer token IDs.")
    if not value:
        raise ValueError(f"{location} must not be empty.")
    return value


@dataclass(frozen=True, slots=True)
class TokenizedSFTExample:
    """一条已经对齐输入、Attention Mask和监督Labels的训练样本。"""

    example_id: str
    input_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]
    labels: tuple[int, ...]
    prompt_token_count: int
    supervised_token_count: int

    def __post_init__(self) -> None:
        sequence_length = len(self.input_ids)
        if sequence_length == 0:
            raise ValueError("input_ids must not be empty.")
        if len(self.attention_mask) != sequence_length:
            raise ValueError("attention_mask length must match input_ids.")
        if len(self.labels) != sequence_length:
            raise ValueError("labels length must match input_ids.")
        if any(mask != 1 for mask in self.attention_mask):
            raise ValueError("an unpadded example must use an all-one attention_mask.")
        if self.prompt_token_count + self.supervised_token_count > sequence_length:
            raise ValueError("token counts exceed the input sequence length.")
        if sum(label != IGNORE_INDEX for label in self.labels) != (
            self.supervised_token_count
        ):
            raise ValueError("labels do not match supervised_token_count.")

    @property
    def total_token_count(self) -> int:
        """返回Chat Template后的完整序列长度。"""
        return len(self.input_ids)


def tokenize_sft_decision_example(
    example: SFTDecisionExample,
    tokenizer: ChatTemplateTokenizer,
    *,
    max_length: int = 2048,
) -> TokenizedSFTExample:
    """Tokenize单步样本，并只监督Action与其后的EOS。

    先渲染System/User并添加Assistant起始标记，再渲染包含目标Action的完整
    对话。完整Token必须以前缀Token开头；二者的差值才是模型要生成的区域。
    Qwen模板会在EOS后追加换行，因此Labels只保留到后缀中的唯一EOS为止，
    其余System/User/Assistant前缀及EOS后模板Token全部设为``-100``。
    """
    if not isinstance(example, SFTDecisionExample):
        raise TypeError("example must be an SFTDecisionExample.")
    if isinstance(max_length, bool) or not isinstance(max_length, int):
        raise TypeError("max_length must be an integer.")
    if max_length <= 0:
        raise ValueError("max_length must be positive.")

    prompt_ids = _require_token_ids(
        tokenizer.apply_chat_template(
            example.messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
        ),
        "prompt_ids",
    )
    full_ids = _require_token_ids(
        tokenizer.apply_chat_template(
            example.messages + [example.target_action],
            tokenize=True,
            add_generation_prompt=False,
            return_dict=False,
        ),
        "full_ids",
    )
    if len(full_ids) > max_length:
        raise SFTSequenceTooLongError(
            f"tokenized example length {len(full_ids)} exceeds max_length "
            f"{max_length}; silent truncation is forbidden."
        )
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("full chat tokens do not start with generation prompt tokens.")

    eos_token_id = tokenizer.eos_token_id
    if isinstance(eos_token_id, bool) or not isinstance(eos_token_id, int):
        raise ValueError("tokenizer must define one integer eos_token_id.")
    assistant_suffix = full_ids[len(prompt_ids) :]
    eos_offsets = [
        offset
        for offset, token_id in enumerate(assistant_suffix)
        if token_id == eos_token_id
    ]
    if len(eos_offsets) != 1:
        raise ValueError(
            "assistant suffix must contain exactly one EOS token; "
            f"found {len(eos_offsets)}."
        )

    # end为开区间：把Action与EOS纳入监督，EOS后的模板换行继续忽略。
    supervised_start = len(prompt_ids)
    supervised_end = supervised_start + eos_offsets[0] + 1
    labels = [IGNORE_INDEX] * len(full_ids)
    labels[supervised_start:supervised_end] = full_ids[
        supervised_start:supervised_end
    ]

    return TokenizedSFTExample(
        example_id=example.example_id,
        input_ids=tuple(full_ids),
        attention_mask=(1,) * len(full_ids),
        labels=tuple(labels),
        prompt_token_count=len(prompt_ids),
        supervised_token_count=supervised_end - supervised_start,
    )
