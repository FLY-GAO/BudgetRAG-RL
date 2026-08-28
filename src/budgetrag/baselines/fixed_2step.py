"""Fixed 2-Step RAG 的Query协议与两次检索上下文处理。"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal, Protocol

from budgetrag.agents.prompting import ChatMessage
from budgetrag.agents.qwen import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    GenerationResult,
)
from budgetrag.baselines.fixed_rag import (
    FIXED_RAG_SYSTEM_PROMPT,
    render_fixed_rag_context,
)
from budgetrag.environment.action_parser import ActionParseError, parse_action
from budgetrag.environment.actions import SearchAction
from budgetrag.environment.observation import (
    ObservedDocument,
    SearchObservation,
    build_search_observation,
)
from budgetrag.evaluation.answer_metrics import normalize_answer
from budgetrag.retrieval.bm25 import SearchResult


FIXED_2STEP_QUERY_PROMPT_VERSION = "fixed_2step_query_v3"
FIXED_2STEP_ANSWER_PROMPT_VERSION = "fixed_2step_qa_v1"
FIXED_2STEP_QUERY_SYSTEM_PROMPT = r"""You generate the second and final retrieval query for a fixed two-step RAG system.

The first search has already used the original question. Read its retrieved context and identify what information is still missing.

Return exactly one JSON object and no markdown, explanation, or extra text:
{"action":"search","query":"a focused second search query"}

Rules:
- You must use the search action. Do not answer the question in this phase.
- Make the query target the missing bridge or supporting information.
- Do not repeat the original question as the query.
- Use only the question and first-search context shown to you.
- The response must be valid JSON. Write the query as plain, unquoted search
  keywords. Even when a title is quoted in the question or context, remove its
  quotation marks instead of copying them into the query value.
- Example: for a title shown as "Example Movie", a valid response is
  {"action":"search","query":"Example Movie cast"}
- Before responding, verify that a strict JSON parser can parse the entire output.
"""


class Fixed2Retriever(Protocol):
    """Fixed 2-Step依赖的最小Retriever接口。"""

    def search(self, query: str, top_k: int) -> Sequence[SearchResult]:
        """根据一次可信Query返回固定Top-K段落。"""
        ...


class Fixed2Generator(Protocol):
    """Fixed 2-Step两次模型调用共用的最小生成接口。"""

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_new_tokens: int,
    ) -> GenerationResult:
        """生成第二个Query或最终答案，并返回本次Token成本。"""
        ...

    def count_text_tokens(self, text: str) -> int:
        """使用生成所用的同一Tokenizer统计检索上下文Token数。"""
        ...


@dataclass(frozen=True, slots=True)
class Fixed2StepConfig:
    """固定影响Fixed 2-Step可比性的检索与两阶段生成配置。"""

    top_k: int = 5
    query_max_new_tokens: int = 64
    answer_max_new_tokens: int = 64
    model_id: str = DEFAULT_MODEL_ID
    model_revision: str = DEFAULT_MODEL_REVISION
    query_prompt_version: str = FIXED_2STEP_QUERY_PROMPT_VERSION
    answer_prompt_version: str = FIXED_2STEP_ANSWER_PROMPT_VERSION

    def __post_init__(self) -> None:
        for field_name, value in (
            ("top_k", self.top_k),
            ("query_max_new_tokens", self.query_max_new_tokens),
            ("answer_max_new_tokens", self.answer_max_new_tokens),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{field_name} must be positive.")
        for field_name, value in (
            ("model_id", self.model_id),
            ("model_revision", self.model_revision),
            ("query_prompt_version", self.query_prompt_version),
            ("answer_prompt_version", self.answer_prompt_version),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string.")
            object.__setattr__(self, field_name, value.strip())

    def to_payload(self) -> dict[str, object]:
        """转换为后续实验结果可保存的稳定配置对象。"""
        return {
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "query_prompt_version": self.query_prompt_version,
            "answer_prompt_version": self.answer_prompt_version,
            "query_max_new_tokens": self.query_max_new_tokens,
            "answer_max_new_tokens": self.answer_max_new_tokens,
            "retriever": {
                "name": "bm25",
                "query_strategy": "model_generated_second_query",
                "top_k": self.top_k,
                "fixed_search_calls": 2,
            },
        }


class Fixed2QueryErrorCode(StrEnum):
    """第二次 Query 阶段特有的稳定错误类别。"""

    ACTION_PARSE_ERROR = "action_parse_error"
    ANSWER_NOT_ALLOWED = "answer_not_allowed"


@dataclass(frozen=True, slots=True)
class Fixed2QueryParseResult:
    """第二次 Query 解析结果，成功动作与错误必须二选一。

    ``action_parse_error`` 保留通用 Action Parser 的细粒度错误，例如非法
    JSON 或多余字段；``answer_not_allowed`` 则表示 JSON 本身合法，但动作
    违反 Fixed 2-Step 必须执行第二次检索的阶段约束。
    """

    action: SearchAction | None = None
    error_code: Fixed2QueryErrorCode | None = None
    error_message: str | None = None
    action_parse_error: ActionParseError | None = None

    def __post_init__(self) -> None:
        if self.action is not None:
            if any(
                value is not None
                for value in (
                    self.error_code,
                    self.error_message,
                    self.action_parse_error,
                )
            ):
                raise ValueError("a successful result must not contain error details.")
            return

        if self.error_code is None or self.error_message is None:
            raise ValueError("an unsuccessful result must contain complete error details.")
        if self.error_code == Fixed2QueryErrorCode.ACTION_PARSE_ERROR:
            if self.action_parse_error is None:
                raise ValueError("action parse error details must be provided.")
        elif self.action_parse_error is not None:
            raise ValueError(
                "action_parse_error is only valid for action_parse_error failures."
            )

    @property
    def is_valid(self) -> bool:
        """表示模型文本是否成为了可执行的第二次 SearchAction。"""
        return self.action is not None


@dataclass(frozen=True, slots=True)
class Fixed2ContextDocument:
    """合并上下文中的唯一文档及其首次出现位置。

    ``document.rank`` 仍表示它在原始那次Search中的排名；``search_number``
    补充说明它来自第一次还是第二次检索，避免把两次不可比的BM25排名和
    分数误当成一次全局排名。
    """

    search_number: Literal[1, 2]
    document: ObservedDocument

    def __post_init__(self) -> None:
        if self.search_number not in (1, 2):
            raise ValueError("search_number must be 1 or 2.")
        if not isinstance(self.document, ObservedDocument):
            raise TypeError("document must be an ObservedDocument.")


@dataclass(frozen=True, slots=True)
class Fixed2MergedContext:
    """两次Observation形成的确定性、去重后最终上下文视图。"""

    documents: tuple[Fixed2ContextDocument, ...]
    duplicate_document_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.documents, tuple):
            raise TypeError("documents must be a tuple.")
        if not isinstance(self.duplicate_document_ids, tuple):
            raise TypeError("duplicate_document_ids must be a tuple.")

        document_ids = [item.document.doc_id for item in self.documents]
        if len(document_ids) != len(set(document_ids)):
            raise ValueError("merged documents must have unique document IDs.")
        if len(self.duplicate_document_ids) != len(
            set(self.duplicate_document_ids)
        ):
            raise ValueError("duplicate document IDs must be unique.")
        if not set(self.duplicate_document_ids).issubset(document_ids):
            raise ValueError(
                "every duplicate document ID must exist in merged documents."
            )

    @property
    def unique_document_count(self) -> int:
        """返回最终Answer Prompt可见的唯一文档数。"""
        return len(self.documents)

    @property
    def duplicate_document_count(self) -> int:
        """返回第二次检索中与第一次检索重复的文档数。"""
        return len(self.duplicate_document_ids)


def merge_fixed_2step_observations(
    first_observation: SearchObservation,
    second_observation: SearchObservation,
) -> Fixed2MergedContext:
    """按Search 1→Search 2顺序合并文档，并按稳定``doc_id``去重。

    每次Observation内部已经按Retriever排名排列，所以只需稳定遍历。重复
    文档保留第一次出现的对象和来源；这既避免最终Prompt重复消费相同文本，
    也不会篡改第二次检索确实发生过的事实，原始Observation仍由完整结果保存。
    """
    if not isinstance(first_observation, SearchObservation):
        raise TypeError("first_observation must be a SearchObservation.")
    if not isinstance(second_observation, SearchObservation):
        raise TypeError("second_observation must be a SearchObservation.")

    seen_document_ids: set[str] = set()
    merged_documents: list[Fixed2ContextDocument] = []
    duplicate_document_ids: list[str] = []

    for search_number, observation in (
        (1, first_observation),
        (2, second_observation),
    ):
        for document in observation.documents:
            if document.doc_id in seen_document_ids:
                # 单次Observation已保证doc_id唯一，所以这里只会命中跨搜索重复。
                duplicate_document_ids.append(document.doc_id)
                continue
            seen_document_ids.add(document.doc_id)
            merged_documents.append(
                Fixed2ContextDocument(
                    search_number=search_number,
                    document=document,
                )
            )

    return Fixed2MergedContext(
        documents=tuple(merged_documents),
        duplicate_document_ids=tuple(duplicate_document_ids),
    )


def render_fixed_2step_context(merged_context: Fixed2MergedContext) -> str:
    """把去重视图渲染为最终Reader可见的确定性文本。

    搜索来源与原始排名帮助模型理解文档来自哪一次检索，但BM25分数、稳定
    ID和重复诊断仅供程序离线分析，不进入Prompt以免增加无效Token或暗示
    两次Query的分数可以直接比较。
    """
    if not isinstance(merged_context, Fixed2MergedContext):
        raise TypeError("merged_context must be a Fixed2MergedContext.")
    if not merged_context.documents:
        return "(no documents retrieved)"

    blocks: list[str] = []
    for item in merged_context.documents:
        document = item.document
        lines = [
            f"[Search {item.search_number}, Document {document.rank}]",
            f"Title: {document.title}",
        ]
        lines.extend(f"- {sentence.text}" for sentence in document.sentences)
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def render_fixed_2step_answer_messages(
    question: str,
    first_observation: SearchObservation,
    second_observation: SearchObservation,
) -> list[ChatMessage]:
    """构造Fixed 2-Step最终答案生成消息，不接收任何Gold字段。

    最终Reader复用Fixed RAG相同的System指令，使两种Baseline的回答要求
    保持一致。User消息增加两个真实Query和按``doc_id``去重后的文档视图；
    合并过程不会改变或覆盖原始Observation。
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")
    if not isinstance(first_observation, SearchObservation):
        raise TypeError("first_observation must be a SearchObservation.")
    if not isinstance(second_observation, SearchObservation):
        raise TypeError("second_observation must be a SearchObservation.")

    normalized_question = question.strip()
    if first_observation.query != normalized_question:
        raise ValueError(
            "first observation query must equal the original question."
        )

    merged_context = merge_fixed_2step_observations(
        first_observation,
        second_observation,
    )
    context = render_fixed_2step_context(merged_context)
    return [
        {"role": "system", "content": FIXED_RAG_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Question:\n{normalized_question}\n\n"
                "Search queries:\n"
                f"1. {first_observation.query}\n"
                f"2. {second_observation.query}\n\n"
                f"Retrieved context:\n{context}"
            ),
        },
    ]


def render_fixed_2step_query_messages(
    question: str,
    first_observation: SearchObservation,
) -> list[ChatMessage]:
    """用原问题和第一次检索结果构造第二次 Query 的模型消息。

    第一次检索是 Fixed 2-Step 的确定性步骤，所以 Observation 中的 Query
    必须等于原问题。Prompt 只展示标题和句子原文，不泄漏 Gold Answer、
    Supporting Facts、BM25 分数或内部稳定 ID。
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")
    if not isinstance(first_observation, SearchObservation):
        raise TypeError("first_observation must be a SearchObservation.")

    normalized_question = question.strip()
    if first_observation.query != normalized_question:
        raise ValueError(
            "first observation query must equal the original question."
        )

    context = render_fixed_rag_context(first_observation)
    return [
        {"role": "system", "content": FIXED_2STEP_QUERY_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Question:\n{normalized_question}\n\n"
                f"First search query:\n{first_observation.query}\n\n"
                f"First search context:\n{context}\n\n"
                "Generate the second and final search action."
            ),
        },
    ]


def parse_fixed_2step_query(raw_text: str) -> Fixed2QueryParseResult:
    """复用通用严格 Parser，并额外禁止第二次 Query 阶段提前 Answer。

    这里不从非法文本中提取或修复 Query，也不把 Answer 偷换成 Search。
    这些错误属于后续 Baseline 需要真实统计的模型行为，而不是程序异常。
    """
    parsed = parse_action(raw_text)
    if parsed.error is not None:
        return Fixed2QueryParseResult(
            error_code=Fixed2QueryErrorCode.ACTION_PARSE_ERROR,
            error_message=parsed.error.message,
            action_parse_error=parsed.error,
        )
    if not isinstance(parsed.action, SearchAction):
        return Fixed2QueryParseResult(
            error_code=Fixed2QueryErrorCode.ANSWER_NOT_ALLOWED,
            error_message=(
                "the second-query phase requires a search action; "
                "answer actions are not allowed."
            ),
        )
    return Fixed2QueryParseResult(action=parsed.action)


def _normalized_query_for_comparison(query: str) -> str:
    """只用于重复Query诊断，不改写真正交给Retriever的Query。"""
    return " ".join(query.casefold().split())


class Fixed2StepErrorCode(StrEnum):
    """可归因于模型行为、供批量实验统计的Fixed 2-Step错误。"""

    SECOND_QUERY_ACTION_PARSE_ERROR = "second_query_action_parse_error"
    SECOND_QUERY_ANSWER_NOT_ALLOWED = "second_query_answer_not_allowed"
    EMPTY_ANSWER = "empty_answer"


@dataclass(frozen=True, slots=True)
class Fixed2StepResult:
    """一条Fixed 2-Step预测及实际发生的搜索、生成和成本。"""

    sample_id: str
    question: str
    first_observation: SearchObservation
    second_query_raw_output: str
    second_query_action: SearchAction | None
    second_observation: SearchObservation | None
    merged_context: Fixed2MergedContext | None
    answer_raw_output: str | None
    predicted_answer: str | None
    normalized_answer: str | None
    first_context_token_count: int
    final_context_token_count: int
    query_input_token_count: int
    query_generated_token_count: int
    answer_input_token_count: int
    answer_generated_token_count: int
    config: Fixed2StepConfig
    error_code: Fixed2StepErrorCode | None
    error_message: str | None
    second_query_parse_error: ActionParseError | None
    schema_version: int = field(default=1, init=False)

    def __post_init__(self) -> None:
        for field_name, value in (
            ("sample_id", self.sample_id),
            ("question", self.question),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string.")
            object.__setattr__(self, field_name, value.strip())
        if not isinstance(self.config, Fixed2StepConfig):
            raise TypeError("config must be a Fixed2StepConfig.")
        if not isinstance(self.first_observation, SearchObservation):
            raise TypeError("first_observation must be a SearchObservation.")
        if self.first_observation.query != self.question:
            raise ValueError("first observation query must equal question.")
        if len(self.first_observation.documents) > self.config.top_k:
            raise ValueError("first retrieved document count exceeds config.top_k.")

        if not isinstance(self.second_query_raw_output, str):
            raise TypeError("second_query_raw_output must be a string.")
        parsed_query = parse_fixed_2step_query(self.second_query_raw_output)

        for field_name, value in (
            ("first_context_token_count", self.first_context_token_count),
            ("final_context_token_count", self.final_context_token_count),
            ("query_input_token_count", self.query_input_token_count),
            ("query_generated_token_count", self.query_generated_token_count),
            ("answer_input_token_count", self.answer_input_token_count),
            ("answer_generated_token_count", self.answer_generated_token_count),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an integer.")
            if value < 0:
                raise ValueError(f"{field_name} must not be negative.")
        if bool(self.first_observation.documents) != bool(
            self.first_context_token_count
        ):
            raise ValueError(
                "first context tokens must be positive exactly when documents exist."
            )
        if self.first_context_token_count > self.query_input_token_count:
            raise ValueError(
                "first context tokens must not exceed query input tokens."
            )
        if self.query_generated_token_count > self.config.query_max_new_tokens:
            raise ValueError(
                "query generated tokens exceed query_max_new_tokens."
            )
        if self.answer_generated_token_count > self.config.answer_max_new_tokens:
            raise ValueError(
                "answer generated tokens exceed answer_max_new_tokens."
            )

        has_error = self.error_code is not None or self.error_message is not None
        if (self.error_code is None) != (self.error_message is None):
            raise ValueError("error_code and error_message must appear together.")
        if self.error_message is not None and not self.error_message:
            raise ValueError("error_message must not be empty.")

        if self.second_query_action is None:
            self._validate_query_failure(parsed_query)
            return
        if not isinstance(self.second_query_action, SearchAction):
            raise TypeError("second_query_action must be a SearchAction or None.")
        self._validate_second_search_and_answer(parsed_query, has_error)

    def _validate_query_failure(
        self,
        parsed_query: Fixed2QueryParseResult,
    ) -> None:
        """验证第二次Query阶段终止后的字段和实际成本。"""
        if parsed_query.is_valid:
            raise ValueError("missing second_query_action for a valid query output.")
        if any(
            value is not None
            for value in (
                self.second_observation,
                self.merged_context,
                self.answer_raw_output,
                self.predicted_answer,
                self.normalized_answer,
            )
        ):
            raise ValueError("query failure must not contain second-stage results.")
        if any(
            value != 0
            for value in (
                self.final_context_token_count,
                self.answer_input_token_count,
                self.answer_generated_token_count,
            )
        ):
            raise ValueError("query failure must not contain second-stage token cost.")

        if parsed_query.error_code == Fixed2QueryErrorCode.ACTION_PARSE_ERROR:
            expected_error = Fixed2StepErrorCode.SECOND_QUERY_ACTION_PARSE_ERROR
            if self.second_query_parse_error != parsed_query.action_parse_error:
                raise ValueError("second_query_parse_error does not match raw output.")
        else:
            expected_error = Fixed2StepErrorCode.SECOND_QUERY_ANSWER_NOT_ALLOWED
            if self.second_query_parse_error is not None:
                raise ValueError("answer-not-allowed must not contain parse error.")
        if self.error_code != expected_error:
            raise ValueError("error_code does not match second query failure.")
        if self.error_message != parsed_query.error_message:
            raise ValueError("error_message does not match second query failure.")

    def _validate_second_search_and_answer(
        self,
        parsed_query: Fixed2QueryParseResult,
        has_error: bool,
    ) -> None:
        """验证第二次检索已发生后的Observation、答案与错误状态。"""
        if parsed_query.action != self.second_query_action:
            raise ValueError(
                "second_query_raw_output does not match second_query_action."
            )
        if self.second_query_parse_error is not None:
            raise ValueError("valid second query must not contain parse error.")
        if not isinstance(self.second_observation, SearchObservation):
            raise TypeError("second_observation must be a SearchObservation.")
        if self.second_observation.query != self.second_query_action.query:
            raise ValueError(
                "second observation query must equal second_query_action.query."
            )
        if len(self.second_observation.documents) > self.config.top_k:
            raise ValueError("second retrieved document count exceeds config.top_k.")
        if not isinstance(self.merged_context, Fixed2MergedContext):
            raise TypeError("merged_context must be a Fixed2MergedContext.")
        expected_merge = merge_fixed_2step_observations(
            self.first_observation,
            self.second_observation,
        )
        if self.merged_context != expected_merge:
            raise ValueError("merged_context does not match the two observations.")
        if bool(self.merged_context.documents) != bool(
            self.final_context_token_count
        ):
            raise ValueError(
                "final context tokens must be positive exactly when documents exist."
            )
        if self.final_context_token_count > self.answer_input_token_count:
            raise ValueError(
                "final context tokens must not exceed answer input tokens."
            )
        if not isinstance(self.answer_raw_output, str):
            raise TypeError("answer_raw_output must be a string after second search.")

        stripped_answer = self.answer_raw_output.strip()
        if self.error_code == Fixed2StepErrorCode.EMPTY_ANSWER:
            if stripped_answer:
                raise ValueError("empty_answer error requires empty model output.")
            if self.predicted_answer is not None or self.normalized_answer is not None:
                raise ValueError("empty answer must not contain a prediction.")
            return
        if has_error:
            raise ValueError("unknown error for completed second search.")
        if not isinstance(self.predicted_answer, str) or not self.predicted_answer:
            raise ValueError("successful prediction requires predicted_answer.")
        if stripped_answer != self.predicted_answer:
            raise ValueError("predicted_answer must equal stripped answer_raw_output.")
        if self.normalized_answer != normalize_answer(self.predicted_answer):
            raise ValueError("normalized_answer does not match predicted_answer.")

    @property
    def is_valid(self) -> bool:
        """表示第二次Query和最终答案均可用于Answer指标。"""
        return self.error_code is None

    @property
    def search_call_count(self) -> int:
        """返回实际发生的检索次数；Query失败时只有第一次检索。"""
        return 1 + int(self.second_observation is not None)

    @property
    def is_duplicate_query(self) -> bool | None:
        """诊断第二次Query是否仅在大小写或空白上区别于原问题。"""
        if self.second_query_action is None:
            return None
        return _normalized_query_for_comparison(
            self.question
        ) == _normalized_query_for_comparison(self.second_query_action.query)

    @property
    def retrieved_document_count(self) -> int:
        """返回两次Retriever实际返回的文档数，重复文档也分别计入。"""
        second_count = (
            len(self.second_observation.documents)
            if self.second_observation is not None
            else 0
        )
        return len(self.first_observation.documents) + second_count

    @property
    def unique_document_count(self) -> int:
        """返回最终Answer Prompt中去重后的文档数。"""
        if self.merged_context is None:
            return len(self.first_observation.documents)
        return self.merged_context.unique_document_count

    @property
    def duplicate_document_count(self) -> int:
        """返回第二次检索中与第一次重复的文档数。"""
        if self.merged_context is None:
            return 0
        return self.merged_context.duplicate_document_count

    @property
    def retrieved_context_token_count(self) -> int:
        """返回两次模型调用实际读取的检索上下文Token总量。"""
        return self.first_context_token_count + self.final_context_token_count

    @property
    def input_token_count(self) -> int:
        """返回Query生成与答案生成的完整输入Token总量。"""
        return self.query_input_token_count + self.answer_input_token_count

    @property
    def generated_token_count(self) -> int:
        """返回Query生成与答案生成的新Token总量。"""
        return self.query_generated_token_count + self.answer_generated_token_count

    @property
    def total_token_count(self) -> int:
        """返回两次模型调用的输入与生成Token之和。"""
        return self.input_token_count + self.generated_token_count

    @staticmethod
    def _observation_to_payload(
        observation: SearchObservation,
    ) -> dict[str, object]:
        """把一次Observation转换为不含Gold的JSON兼容对象。"""
        return {
            "query": observation.query,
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
                for document in observation.documents
            ],
        }

    def to_payload(self) -> dict[str, object]:
        """输出不含Gold的版本化逐样本结果Payload。

        ``merged_context``只保存指向原始Observation文档的稳定引用，避免
        重复保存标题和句子；Search/Token/文档统计属于可重算冗余字段，后续
        严格恢复时必须与基础字段一致，不能直接信任磁盘中的汇总数字。
        """
        merged_payload = (
            {
                "documents": [
                    {
                        "search_number": item.search_number,
                        "doc_id": item.document.doc_id,
                        "rank": item.document.rank,
                    }
                    for item in self.merged_context.documents
                ],
                "duplicate_document_ids": list(
                    self.merged_context.duplicate_document_ids
                ),
            }
            if self.merged_context is not None
            else None
        )
        query_parse_error_payload = (
            {
                "code": self.second_query_parse_error.code.value,
                "message": self.second_query_parse_error.message,
            }
            if self.second_query_parse_error is not None
            else None
        )
        result_error_payload = (
            {
                "code": self.error_code.value,
                "message": self.error_message,
            }
            if self.error_code is not None
            else None
        )
        return {
            "schema_version": self.schema_version,
            "method": "fixed_2step_rag",
            "sample_id": self.sample_id,
            "question": self.question,
            "retrieval": {
                "search_calls": self.search_call_count,
                "first": self._observation_to_payload(self.first_observation),
                "second": (
                    self._observation_to_payload(self.second_observation)
                    if self.second_observation is not None
                    else None
                ),
                "merged_context": merged_payload,
                "diagnostics": {
                    "duplicate_query": self.is_duplicate_query,
                    "retrieved_documents": self.retrieved_document_count,
                    "unique_documents": self.unique_document_count,
                    "duplicate_documents": self.duplicate_document_count,
                },
            },
            "second_query_generation": {
                "raw_output": self.second_query_raw_output,
                "action": (
                    self.second_query_action.to_payload()
                    if self.second_query_action is not None
                    else None
                ),
                "parse_error": query_parse_error_payload,
            },
            "prediction": {
                "raw_output": self.answer_raw_output,
                "answer": self.predicted_answer,
                "normalized_answer": self.normalized_answer,
            },
            "error": result_error_payload,
            "token_usage": {
                "retrieved_context": {
                    "first": self.first_context_token_count,
                    "final": self.final_context_token_count,
                    "total": self.retrieved_context_token_count,
                },
                "query_generation": {
                    "input": self.query_input_token_count,
                    "generated": self.query_generated_token_count,
                    "total": (
                        self.query_input_token_count
                        + self.query_generated_token_count
                    ),
                },
                "answer_generation": {
                    "input": self.answer_input_token_count,
                    "generated": self.answer_generated_token_count,
                    "total": (
                        self.answer_input_token_count
                        + self.answer_generated_token_count
                    ),
                },
                "input": self.input_token_count,
                "generated": self.generated_token_count,
                "total": self.total_token_count,
            },
            "config": self.config.to_payload(),
        }


def _count_nonempty_context_tokens(
    generator: Fixed2Generator,
    rendered_context: str,
    *,
    has_documents: bool,
) -> int:
    """空检索记0；非空Context使用真实Generator的Tokenizer计数。"""
    if not has_documents:
        return 0
    token_count = generator.count_text_tokens(rendered_context)
    if isinstance(token_count, bool) or not isinstance(token_count, int):
        raise TypeError("generator.count_text_tokens must return an integer.")
    if token_count <= 0:
        raise ValueError(
            "generator.count_text_tokens must be positive for non-empty context."
        )
    return token_count


def run_fixed_2step(
    sample_id: str,
    question: str,
    retriever: Fixed2Retriever,
    generator: Fixed2Generator,
    *,
    config: Fixed2StepConfig,
) -> Fixed2StepResult:
    """执行一条Fixed 2-Step，并把预期模型错误转换为可统计结果。

    函数签名不接收Gold。第二次Query非法时在第一次搜索后停止，最终空
    答案则保留已经发生的两次搜索和两次生成成本；两者都不做启发式修复。
    Retriever、Tokenizer、模型或返回类型异常仍向上抛出，避免把实验故障
    伪装成模型行为。
    """
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("sample_id must be a non-empty string.")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")
    if not isinstance(config, Fixed2StepConfig):
        raise TypeError("config must be a Fixed2StepConfig.")

    normalized_question = question.strip()
    first_results = retriever.search(normalized_question, top_k=config.top_k)
    first_observation = build_search_observation(
        SearchAction(normalized_question),
        first_results,
    )
    first_context = render_fixed_rag_context(first_observation)
    first_context_tokens = _count_nonempty_context_tokens(
        generator,
        first_context,
        has_documents=bool(first_observation.documents),
    )

    query_generation = generator.generate(
        render_fixed_2step_query_messages(
            normalized_question,
            first_observation,
        ),
        max_new_tokens=config.query_max_new_tokens,
    )
    if not isinstance(query_generation, GenerationResult):
        raise TypeError("generator.generate must return GenerationResult.")
    parsed_query = parse_fixed_2step_query(query_generation.raw_text)
    if not parsed_query.is_valid or parsed_query.action is None:
        error_code = (
            Fixed2StepErrorCode.SECOND_QUERY_ACTION_PARSE_ERROR
            if parsed_query.error_code
            == Fixed2QueryErrorCode.ACTION_PARSE_ERROR
            else Fixed2StepErrorCode.SECOND_QUERY_ANSWER_NOT_ALLOWED
        )
        return Fixed2StepResult(
            sample_id=sample_id,
            question=normalized_question,
            first_observation=first_observation,
            second_query_raw_output=query_generation.raw_text,
            second_query_action=None,
            second_observation=None,
            merged_context=None,
            answer_raw_output=None,
            predicted_answer=None,
            normalized_answer=None,
            first_context_token_count=first_context_tokens,
            final_context_token_count=0,
            query_input_token_count=query_generation.input_token_count,
            query_generated_token_count=query_generation.generated_token_count,
            answer_input_token_count=0,
            answer_generated_token_count=0,
            config=config,
            error_code=error_code,
            error_message=parsed_query.error_message,
            second_query_parse_error=parsed_query.action_parse_error,
        )

    second_results = retriever.search(
        parsed_query.action.query,
        top_k=config.top_k,
    )
    second_observation = build_search_observation(
        parsed_query.action,
        second_results,
    )
    merged_context = merge_fixed_2step_observations(
        first_observation,
        second_observation,
    )
    final_context = render_fixed_2step_context(merged_context)
    final_context_tokens = _count_nonempty_context_tokens(
        generator,
        final_context,
        has_documents=bool(merged_context.documents),
    )

    answer_generation = generator.generate(
        render_fixed_2step_answer_messages(
            normalized_question,
            first_observation,
            second_observation,
        ),
        max_new_tokens=config.answer_max_new_tokens,
    )
    if not isinstance(answer_generation, GenerationResult):
        raise TypeError("generator.generate must return GenerationResult.")
    predicted_answer = answer_generation.raw_text.strip()
    if not predicted_answer:
        return Fixed2StepResult(
            sample_id=sample_id,
            question=normalized_question,
            first_observation=first_observation,
            second_query_raw_output=query_generation.raw_text,
            second_query_action=parsed_query.action,
            second_observation=second_observation,
            merged_context=merged_context,
            answer_raw_output=answer_generation.raw_text,
            predicted_answer=None,
            normalized_answer=None,
            first_context_token_count=first_context_tokens,
            final_context_token_count=final_context_tokens,
            query_input_token_count=query_generation.input_token_count,
            query_generated_token_count=query_generation.generated_token_count,
            answer_input_token_count=answer_generation.input_token_count,
            answer_generated_token_count=answer_generation.generated_token_count,
            config=config,
            error_code=Fixed2StepErrorCode.EMPTY_ANSWER,
            error_message="model returned an empty final answer.",
            second_query_parse_error=None,
        )

    return Fixed2StepResult(
        sample_id=sample_id,
        question=normalized_question,
        first_observation=first_observation,
        second_query_raw_output=query_generation.raw_text,
        second_query_action=parsed_query.action,
        second_observation=second_observation,
        merged_context=merged_context,
        answer_raw_output=answer_generation.raw_text,
        predicted_answer=predicted_answer,
        normalized_answer=normalize_answer(predicted_answer),
        first_context_token_count=first_context_tokens,
        final_context_token_count=final_context_tokens,
        query_input_token_count=query_generation.input_token_count,
        query_generated_token_count=query_generation.generated_token_count,
        answer_input_token_count=answer_generation.input_token_count,
        answer_generated_token_count=answer_generation.generated_token_count,
        config=config,
        error_code=None,
        error_message=None,
        second_query_parse_error=None,
    )
