"""不使用Retriever的Direct LLM Baseline及其逐样本结果Schema。"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

from budgetrag.agents.prompting import ChatMessage
from budgetrag.agents.qwen import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    GenerationResult,
)
from budgetrag.evaluation.answer_metrics import normalize_answer


DIRECT_PROMPT_VERSION = "direct_qa_v1"
DIRECT_SYSTEM_PROMPT = """Answer the question using your internal knowledge.

Return only the shortest final answer. Do not include explanation, reasoning, labels, or extra text.
"""


class DirectGenerator(Protocol):
    """Direct Baseline依赖的最小生成接口，兼容真实Qwen和测试Fake。"""

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_new_tokens: int,
    ) -> GenerationResult:
        """根据Question消息生成最终答案文本。"""
        ...


class DirectPredictionErrorCode(StrEnum):
    """当前Direct输出中可以稳定识别的模型行为错误。"""

    EMPTY_OUTPUT = "empty_output"


@dataclass(frozen=True, slots=True)
class DirectBaselineConfig:
    """固定影响Direct结果可比性的模型、Prompt和生成配置。"""

    max_new_tokens: int = 64
    model_id: str = DEFAULT_MODEL_ID
    model_revision: str = DEFAULT_MODEL_REVISION
    prompt_version: str = DIRECT_PROMPT_VERSION

    def __post_init__(self) -> None:
        if isinstance(self.max_new_tokens, bool) or not isinstance(
            self.max_new_tokens,
            int,
        ):
            raise TypeError("max_new_tokens must be an integer.")
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive.")
        for field_name, value in (
            ("model_id", self.model_id),
            ("model_revision", self.model_revision),
            ("prompt_version", self.prompt_version),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string.")
            object.__setattr__(self, field_name, value.strip())

    def to_payload(self) -> dict[str, object]:
        """转换为可写入实验结果的稳定配置对象。"""
        return {
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "prompt_version": self.prompt_version,
            "max_new_tokens": self.max_new_tokens,
        }


@dataclass(frozen=True, slots=True)
class DirectBaselineResult:
    """一条Direct预测及其输入边界、Token成本和解析状态。"""

    sample_id: str
    question: str
    raw_output: str
    predicted_answer: str | None
    normalized_answer: str | None
    input_token_count: int
    generated_token_count: int
    config: DirectBaselineConfig
    error_code: DirectPredictionErrorCode | None = None
    error_message: str | None = None
    schema_version: int = field(default=1, init=False)

    def __post_init__(self) -> None:
        for field_name, value in (
            ("sample_id", self.sample_id),
            ("question", self.question),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string.")
            object.__setattr__(self, field_name, value.strip())
        if not isinstance(self.raw_output, str):
            raise TypeError("raw_output must be a string.")
        for field_name, value in (
            ("input_token_count", self.input_token_count),
            ("generated_token_count", self.generated_token_count),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an integer.")
            if value < 0:
                raise ValueError(f"{field_name} must not be negative.")
        if not isinstance(self.config, DirectBaselineConfig):
            raise TypeError("config must be a DirectBaselineConfig.")
        if self.generated_token_count > self.config.max_new_tokens:
            raise ValueError(
                "generated_token_count must not exceed config.max_new_tokens."
            )

        has_error = self.error_code is not None or self.error_message is not None
        if (self.error_code is None) != (self.error_message is None):
            raise ValueError("error_code and error_message must appear together.")
        if has_error:
            if self.error_code != DirectPredictionErrorCode.EMPTY_OUTPUT:
                raise ValueError("unknown Direct prediction error code.")
            if self.predicted_answer is not None or self.normalized_answer is not None:
                raise ValueError("failed prediction must not contain an answer.")
        else:
            if not isinstance(self.predicted_answer, str) or not self.predicted_answer:
                raise ValueError("successful prediction requires predicted_answer.")
            expected_normalized = normalize_answer(self.predicted_answer)
            if self.normalized_answer != expected_normalized:
                raise ValueError("normalized_answer does not match predicted_answer.")

    @property
    def is_valid(self) -> bool:
        """表示模型是否返回了可交给Answer指标的非空文本。"""
        return self.error_code is None

    @property
    def total_token_count(self) -> int:
        """返回本条Direct预测的输入与生成Token之和。"""
        return self.input_token_count + self.generated_token_count

    @property
    def reached_generation_limit(self) -> bool:
        """表示生成Token数达到上限；该事实本身不等同于确定被截断。"""
        return self.generated_token_count == self.config.max_new_tokens

    def to_payload(self) -> dict[str, object]:
        """输出不含Gold标签的版本化逐样本结果。"""
        return {
            "schema_version": self.schema_version,
            "method": "direct_llm",
            "sample_id": self.sample_id,
            "question": self.question,
            "prediction": {
                "raw_output": self.raw_output,
                "answer": self.predicted_answer,
                "normalized_answer": self.normalized_answer,
                "error": (
                    {
                        "code": self.error_code.value,
                        "message": self.error_message,
                    }
                    if self.error_code is not None
                    else None
                ),
            },
            "token_usage": {
                "input": self.input_token_count,
                "generated": self.generated_token_count,
                "total": self.total_token_count,
            },
            "config": self.config.to_payload(),
        }


def render_direct_messages(question: str) -> list[ChatMessage]:
    """只根据Question构造Direct消息，不接收Context或任何Gold标签。"""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")
    return [
        {"role": "system", "content": DIRECT_SYSTEM_PROMPT},
        {"role": "user", "content": f"Question:\n{question.strip()}"},
    ]


def run_direct_baseline(
    sample_id: str,
    question: str,
    generator: DirectGenerator,
    *,
    config: DirectBaselineConfig,
) -> DirectBaselineResult:
    """运行一条Direct预测，不对模型答案做启发式修补。

    非空输出只会去掉两端空白，然后复用HotpotQA标准化函数；即使模型违反
    Prompt输出了解释，也保留整段文本交给后续EM/F1评价。模型加载、CUDA或
    generate调用异常属于基础设施错误，继续向上抛出，不能伪装成模型答案。
    """
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("sample_id must be a non-empty string.")
    if not isinstance(config, DirectBaselineConfig):
        raise TypeError("config must be a DirectBaselineConfig.")

    messages = render_direct_messages(question)
    generation = generator.generate(
        messages,
        max_new_tokens=config.max_new_tokens,
    )
    if not isinstance(generation, GenerationResult):
        raise TypeError("generator.generate must return GenerationResult.")

    predicted_answer = generation.raw_text.strip()
    if not predicted_answer:
        return DirectBaselineResult(
            sample_id=sample_id,
            question=question,
            raw_output=generation.raw_text,
            predicted_answer=None,
            normalized_answer=None,
            input_token_count=generation.input_token_count,
            generated_token_count=generation.generated_token_count,
            config=config,
            error_code=DirectPredictionErrorCode.EMPTY_OUTPUT,
            error_message="model returned an empty answer.",
        )

    return DirectBaselineResult(
        sample_id=sample_id,
        question=question,
        raw_output=generation.raw_text,
        predicted_answer=predicted_answer,
        normalized_answer=normalize_answer(predicted_answer),
        input_token_count=generation.input_token_count,
        generated_token_count=generation.generated_token_count,
        config=config,
    )
