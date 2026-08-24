"""把 HotpotQA Context 转换为可检索、可引用的语料记录。"""

import json
from collections.abc import Sequence
from hashlib import sha256
from typing import TypedDict


class SentenceRecord(TypedDict):
    """Document 中一条可被 Agent 精确引用的句子。"""

    sent_id: int
    evidence_id: str
    text: str


class DocumentRecord(TypedDict):
    """BM25 的段落级检索记录。"""

    doc_id: str
    title: str
    index_text: str
    sentences: list[SentenceRecord]


def build_document_record(title: str, sentences: Sequence[str]) -> DocumentRecord:
    """根据标题和原始句子构造稳定的段落级语料记录。

    ``doc_id`` 同时依赖标题和完整句子列表，因此同标题、不同内容的段落
    不会被误认为同一文档。哈希输入采用固定 JSON 表示并带有版本号；只要
    原始内容和规则不变，不同机器、不同读取顺序都会生成相同 ID。

    句子文本会原样保存在 ``sentences`` 中，保证 Evidence 能映射回数据集；
    ``index_text`` 只负责提供给 BM25，因而会去掉每句话两端多余空白，再把
    标题和句子连接起来。返回值是普通字典，可直接写入 JSON/JSONL。
    """
    if not isinstance(title, str) or not title.strip():
        raise ValueError("title must be a non-empty string.")
    if isinstance(sentences, (str, bytes)) or not sentences:
        raise ValueError("sentences must be a non-empty sequence of strings.")

    sentence_values = list(sentences)
    if any(not isinstance(sentence, str) for sentence in sentence_values):
        raise ValueError("every sentence must be a string.")

    # 固定字段名、字段顺序和紧凑分隔符，避免仅因 JSON 格式差异产生不同 ID。
    identity_payload = json.dumps(
        {
            "schema_version": 1,
            "title": title,
            "sentences": sentence_values,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = sha256(identity_payload).hexdigest()[:20]
    doc_id = f"hpqa:v1:{digest}"

    sentence_records: list[SentenceRecord] = [
        {
            "sent_id": sent_id,
            "evidence_id": f"{doc_id}:sent:{sent_id}",
            "text": sentence,
        }
        for sent_id, sentence in enumerate(sentence_values)
    ]
    normalized_sentences = " ".join(
        sentence.strip() for sentence in sentence_values
    )

    return {
        "doc_id": doc_id,
        "title": title,
        "index_text": f"{title}\n{normalized_sentences}",
        "sentences": sentence_records,
    }


def build_sample_documents(
    titles: Sequence[str],
    sentence_groups: Sequence[Sequence[str]],
) -> list[DocumentRecord]:
    """把一道 HotpotQA 样本的全部 Context 转换为有序语料记录。

    ``titles[i]`` 必须与 ``sentence_groups[i]`` 属于同一个 Context，返回顺序
    与原始数据保持一致。单题内标题必须唯一，因为官方 Supporting Fact 使用
    ``(title, sent_id)`` 定位证据；标题重复会让这一坐标无法唯一映射。生成后
    还会检查 ``doc_id`` 唯一性，尽早暴露重复内容或极小概率的哈希碰撞。
    """
    if isinstance(titles, (str, bytes)) or not titles:
        raise ValueError("titles must be a non-empty sequence of strings.")
    if isinstance(sentence_groups, (str, bytes)) or not sentence_groups:
        raise ValueError("sentence_groups must be a non-empty sequence.")
    if len(titles) != len(sentence_groups):
        raise ValueError("titles and sentence_groups must have the same length.")
    if any(not isinstance(title, str) for title in titles):
        raise ValueError("every title must be a string.")
    if len(titles) != len(set(titles)):
        raise ValueError("titles must be unique within one sample.")

    documents = [
        build_document_record(title, sentences)
        for title, sentences in zip(titles, sentence_groups, strict=True)
    ]
    doc_ids = [document["doc_id"] for document in documents]
    if len(doc_ids) != len(set(doc_ids)):
        raise ValueError("doc_ids must be unique within one sample.")
    return documents
