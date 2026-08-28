"""使用原问题固定检索一次的Fixed RAG Baseline。"""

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
from budgetrag.environment.actions import SearchAction
from budgetrag.environment.observation import (
    SearchObservation,
    build_search_observation,
)
from budgetrag.evaluation.answer_metrics import normalize_answer
from budgetrag.retrieval.bm25 import SearchResult


FIXED_RAG_PROMPT_VERSION = "fixed_rag_qa_v1"
FIXED_RAG_SYSTEM_PROMPT = """Use the retrieved context to help answer the question.

The context may contain irrelevant information. Return only the shortest final answer. Do not include explanation, reasoning, labels, or extra text.
"""


class FixedRAGRetriever(Protocol):
    """Fixed RAG依赖的最小Retriever接口，兼容BM25Index和测试Fake。"""

    def search(self, query: str, top_k: int) -> Sequence[SearchResult]:
        """根据原问题返回固定Top-K段落。"""
        ...


class FixedRAGGenerator(Protocol):
    """Fixed RAG依赖的最小生成接口，兼容真实Qwen和测试Fake。"""

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_new_tokens: int,
    ) -> GenerationResult:
        """根据Question和一次检索结果生成最终答案。"""
        ...

    def count_text_tokens(self, text: str) -> int:
        """使用与生成相同的Tokenizer统计普通文本Token数。"""
        ...


class FixedRAGPredictionErrorCode(StrEnum):
    """当前Fixed RAG输出中可以稳定识别的模型行为错误。"""

    EMPTY_OUTPUT = "empty_output"


@dataclass(frozen=True, slots=True)
class FixedRAGConfig:
    """固定影响Fixed RAG可比性的生成配置和检索宽度。"""

    top_k: int = 5
    max_new_tokens: int = 64
    model_id: str = DEFAULT_MODEL_ID
    model_revision: str = DEFAULT_MODEL_REVISION
    prompt_version: str = FIXED_RAG_PROMPT_VERSION

    def __post_init__(self) -> None:
        for field_name, value in (
            ("top_k", self.top_k),
            ("max_new_tokens", self.max_new_tokens),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{field_name} must be positive.")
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
            "retriever": {
                "name": "bm25",
                "query_strategy": "original_question",
                "top_k": self.top_k,
            },
        }


def render_fixed_rag_context(observation: SearchObservation) -> str:
    """把一次Top-K Observation渲染成确定性的模型可见Context。

    BM25分数和稳定ID只保存在结果Schema中用于离线诊断，不写进Prompt。
    Fixed RAG只输出答案、不引用Evidence，因此模型只需看到标题和原始句子；
    这样不会让长哈希ID消耗大量无效Token。Gold、Supporting Facts标签和
    Retriever内部``index_text``同样不可见。
    """
    if not isinstance(observation, SearchObservation):
        raise TypeError("observation must be a SearchObservation.")
    if not observation.documents:
        return "(no documents retrieved)"

    blocks: list[str] = []
    for document in observation.documents:
        lines = [
            f"[Document {document.rank}]",
            f"Title: {document.title}",
        ]
        lines.extend(
            f"- {sentence.text}"
            for sentence in document.sentences
        )
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def render_fixed_rag_messages(
    question: str,
    observation: SearchObservation,
) -> list[ChatMessage]:
    """只根据Question和已检索Observation构造Fixed RAG消息。"""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")
    if not isinstance(observation, SearchObservation):
        raise TypeError("observation must be a SearchObservation.")
    normalized_question = question.strip()
    if observation.query != normalized_question:
        raise ValueError("observation query must equal the original question.")

    context = render_fixed_rag_context(observation)
    return [
        {"role": "system", "content": FIXED_RAG_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Question:\n{normalized_question}\n\n"
                f"Retrieved context:\n{context}"
            ),
        },
    ]


@dataclass(frozen=True, slots=True)
class FixedRAGResult:
    """一条Fixed RAG预测、一次检索结果和生成成本。"""

    sample_id: str
    question: str
    observation: SearchObservation
    raw_output: str
    predicted_answer: str | None
    normalized_answer: str | None
    retrieved_context_token_count: int
    input_token_count: int
    generated_token_count: int
    config: FixedRAGConfig
    error_code: FixedRAGPredictionErrorCode | None = None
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
        if not isinstance(self.observation, SearchObservation):
            raise TypeError("observation must be a SearchObservation.")
        if self.observation.query != self.question:
            raise ValueError("observation query must equal question.")
        if not isinstance(self.raw_output, str):
            raise TypeError("raw_output must be a string.")
        if not isinstance(self.config, FixedRAGConfig):
            raise TypeError("config must be a FixedRAGConfig.")
        if len(self.observation.documents) > self.config.top_k:
            raise ValueError("retrieved document count must not exceed config.top_k.")
        for field_name, value in (
            ("retrieved_context_token_count", self.retrieved_context_token_count),
            ("input_token_count", self.input_token_count),
            ("generated_token_count", self.generated_token_count),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an integer.")
            if value < 0:
                raise ValueError(f"{field_name} must not be negative.")
        if self.observation.documents and self.retrieved_context_token_count == 0:
            raise ValueError(
                "retrieved_context_token_count must be positive when documents exist."
            )
        if not self.observation.documents and self.retrieved_context_token_count != 0:
            raise ValueError(
                "retrieved_context_token_count must be zero without documents."
            )
        if self.retrieved_context_token_count > self.input_token_count:
            raise ValueError(
                "retrieved_context_token_count must not exceed input_token_count."
            )
        if self.generated_token_count > self.config.max_new_tokens:
            raise ValueError(
                "generated_token_count must not exceed config.max_new_tokens."
            )

        has_error = self.error_code is not None or self.error_message is not None
        if (self.error_code is None) != (self.error_message is None):
            raise ValueError("error_code and error_message must appear together.")
        if has_error:
            if self.error_code != FixedRAGPredictionErrorCode.EMPTY_OUTPUT:
                raise ValueError("unknown Fixed RAG prediction error code.")
            if self.predicted_answer is not None or self.normalized_answer is not None:
                raise ValueError("failed prediction must not contain an answer.")
        else:
            if not isinstance(self.predicted_answer, str) or not self.predicted_answer:
                raise ValueError("successful prediction requires predicted_answer.")
            if self.normalized_answer != normalize_answer(self.predicted_answer):
                raise ValueError("normalized_answer does not match predicted_answer.")

    @property
    def is_valid(self) -> bool:
        """表示模型是否返回了可交给Answer指标的非空文本。"""
        return self.error_code is None

    @property
    def search_call_count(self) -> int:
        """Fixed RAG按定义始终固定执行一次检索。"""
        return 1

    @property
    def retrieved_document_count(self) -> int:
        """返回本次实际进入Observation的段落数量。"""
        return len(self.observation.documents)

    @property
    def retrieved_sentence_count(self) -> int:
        """返回本次实际进入Observation的句子数量。"""
        return sum(len(document.sentences) for document in self.observation.documents)

    @property
    def total_token_count(self) -> int:
        """返回完整Prompt输入Token与生成Token之和。"""
        return self.input_token_count + self.generated_token_count

    @property
    def reached_generation_limit(self) -> bool:
        """表示生成Token数达到上限；该事实本身不等同于确定被截断。"""
        return self.generated_token_count == self.config.max_new_tokens

    def to_payload(self) -> dict[str, object]:
        """输出不含Gold标签的版本化逐样本结果。"""
        return {
            "schema_version": self.schema_version,
            "method": "fixed_rag",
            "sample_id": self.sample_id,
            "question": self.question,
            "retrieval": {
                "search_calls": self.search_call_count,
                "query": self.observation.query,
                "documents": [
                    {
                        "rank": document.rank,
                        "score": document.score,
                        "doc_id": document.doc_id,
                        "title": document.title,
                        "sentences": [
                            {
                                "sent_id": sentence.sent_id,
                                "evidence_id": sentence.evidence_id,
                                "text": sentence.text,
                            }
                            for sentence in document.sentences
                        ],
                    }
                    for document in self.observation.documents
                ],
            },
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
                # Retrieved Context属于完整Prompt输入的一部分，不能重复计入total。
                "retrieved_context": self.retrieved_context_token_count,
                "input": self.input_token_count,
                "generated": self.generated_token_count,
                "total": self.total_token_count,
            },
            "config": self.config.to_payload(),
        }


def run_fixed_rag(
    sample_id: str,
    question: str,
    retriever: FixedRAGRetriever,
    generator: FixedRAGGenerator,
    *,
    config: FixedRAGConfig,
) -> FixedRAGResult:
    """使用原问题固定检索一次，再根据Top-K Context生成一条答案。

    函数签名刻意不接收Gold Answer或Supporting Facts。Retriever异常和模型
    加载/生成异常继续向上抛出；它们属于基础设施问题，不能伪装成模型错误。
    """
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("sample_id must be a non-empty string.")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")
    if not isinstance(config, FixedRAGConfig):
        raise TypeError("config must be a FixedRAGConfig.")

    normalized_question = question.strip()
    # Fixed RAG没有Query生成策略：原问题就是唯一一次检索的Query。
    search_results = retriever.search(normalized_question, top_k=config.top_k)
    observation = build_search_observation(
        SearchAction(normalized_question),
        search_results,
    )
    rendered_context = render_fixed_rag_context(observation)
    retrieved_context_token_count = (
        generator.count_text_tokens(rendered_context)
        if observation.documents
        else 0
    )
    if isinstance(retrieved_context_token_count, bool) or not isinstance(
        retrieved_context_token_count,
        int,
    ):
        raise TypeError("generator.count_text_tokens must return an integer.")
    generation = generator.generate(
        render_fixed_rag_messages(normalized_question, observation),
        max_new_tokens=config.max_new_tokens,
    )
    if not isinstance(generation, GenerationResult):
        raise TypeError("generator.generate must return GenerationResult.")

    predicted_answer = generation.raw_text.strip()
    result_fields = {
        "sample_id": sample_id,
        "question": normalized_question,
        "observation": observation,
        "raw_output": generation.raw_text,
        "retrieved_context_token_count": retrieved_context_token_count,
        "input_token_count": generation.input_token_count,
        "generated_token_count": generation.generated_token_count,
        "config": config,
    }
    if not predicted_answer:
        return FixedRAGResult(
            **result_fields,
            predicted_answer=None,
            normalized_answer=None,
            error_code=FixedRAGPredictionErrorCode.EMPTY_OUTPUT,
            error_message="model returned an empty answer.",
        )
    return FixedRAGResult(
        **result_fields,
        predicted_answer=predicted_answer,
        normalized_answer=normalize_answer(predicted_answer),
    )
