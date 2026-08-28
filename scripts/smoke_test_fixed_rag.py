"""用一条固定HotpotQA Debug样本验收真实BM25 + Qwen Fixed RAG。"""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from budgetrag.agents.qwen import QwenGenerator
from budgetrag.baselines.fixed_rag import (
    FixedRAGConfig,
    run_fixed_rag,
)
from budgetrag.evaluation.answer_metrics import answer_f1_score, exact_match_score
from budgetrag.evaluation.evidence_metrics import EvidenceId
from budgetrag.evaluation.retrieval_metrics import retrieval_scores
from budgetrag.retrieval.bm25 import BM25Index
from budgetrag.retrieval.corpus import DocumentRecord


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_MANIFEST_PATH = (
    PROJECT_ROOT / "data/manifests/hotpotqa_debug_corpus_v1.json"
)


def _load_json_object(path: Path) -> dict[str, Any]:
    """读取顶层JSON对象，避免后续在错误Manifest结构上继续运行。"""
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _file_sha256(path: Path) -> str:
    """流式计算文件摘要，用Manifest确认数据没有被静默替换。"""
    digest = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_corpus_record(
    corpus_path: Path,
    sample_id: str | None,
) -> dict[str, Any]:
    """从固定无标签JSONL读取指定样本，默认使用文件第一条。"""
    with corpus_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                raise ValueError(f"Blank corpus JSONL line at {line_number}.")
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"Corpus line {line_number} is not an object.")
            if sample_id is None or record.get("sample_id") == sample_id:
                return record

    if sample_id is None:
        raise ValueError("Corpus JSONL must not be empty.")
    raise ValueError(f"Sample ID is not present in Debug corpus: {sample_id}")


def _train_paths(raw_manifest: dict[str, Any]) -> list[Path]:
    """根据固定Raw Manifest定位两个Train Parquet并检查存在性。"""
    raw_root = PROJECT_ROOT / raw_manifest["storage"]["raw_root"]
    paths = [
        raw_root / file_info["path"]
        for file_info in raw_manifest["splits"]["train"]["files"]
    ]
    missing_paths = [path for path in paths if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(f"Missing Train Parquet files: {missing_paths}")
    return paths


def _load_question(sample_id: str, parquet_paths: list[Path]) -> str:
    """生成前只读取Question列，确保Gold标签尚未进入进程数据流。"""
    for parquet_path in parquet_paths:
        parquet_file = pq.ParquetFile(parquet_path)
        for batch in parquet_file.iter_batches(
            columns=["id", "question"],
            batch_size=1024,
        ):
            for sample in batch.to_pylist():
                if sample["id"] != sample_id:
                    continue
                question = sample["question"]
                if not isinstance(question, str) or not question.strip():
                    raise ValueError(f"Sample {sample_id} has no valid question.")
                return question.strip()
    raise ValueError(f"Sample ID is missing from Train Parquet: {sample_id}")


def _load_gold_after_generation(
    sample_id: str,
    parquet_paths: list[Path],
) -> tuple[str, tuple[EvidenceId, ...]]:
    """模型生成结束后才读取Gold Answer和Supporting Facts。"""
    for parquet_path in parquet_paths:
        parquet_file = pq.ParquetFile(parquet_path)
        for batch in parquet_file.iter_batches(
            columns=["id", "answer", "supporting_facts"],
            batch_size=1024,
        ):
            for sample in batch.to_pylist():
                if sample["id"] != sample_id:
                    continue
                gold_answer = sample["answer"]
                supporting_facts = sample["supporting_facts"]
                if not isinstance(gold_answer, str) or not gold_answer.strip():
                    raise ValueError(f"Sample {sample_id} has no valid Gold answer.")
                if not isinstance(supporting_facts, dict):
                    raise ValueError(
                        f"Sample {sample_id} has invalid Supporting Facts."
                    )
                titles = supporting_facts.get("title")
                sentence_ids = supporting_facts.get("sent_id")
                if not isinstance(titles, list) or not isinstance(sentence_ids, list):
                    raise ValueError(
                        f"Sample {sample_id} has invalid Supporting Fact lists."
                    )
                gold_evidence = tuple(
                    zip(titles, sentence_ids, strict=True)
                )
                if not gold_evidence:
                    raise ValueError(f"Sample {sample_id} has no Gold Evidence.")
                if any(
                    not isinstance(title, str)
                    or not title
                    or isinstance(sent_id, bool)
                    or not isinstance(sent_id, int)
                    or sent_id < 0
                    for title, sent_id in gold_evidence
                ):
                    raise ValueError(
                        f"Sample {sample_id} has invalid Gold Evidence values."
                    )
                return gold_answer.strip(), gold_evidence
    raise ValueError(f"Sample ID is missing from Train Parquet: {sample_id}")


def _prepare_sample(
    sample_id: str | None,
) -> tuple[str, str, list[DocumentRecord], list[Path]]:
    """验证固定语料来源，并只准备生成阶段需要的Question和Context。"""
    corpus_manifest = _load_json_object(CORPUS_MANIFEST_PATH)
    corpus_path = PROJECT_ROOT / corpus_manifest["output"]["path"]
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Debug corpus does not exist: {corpus_path}")
    if corpus_path.stat().st_size != corpus_manifest["output"]["size_bytes"]:
        raise ValueError("Debug corpus size does not match its Manifest.")
    if _file_sha256(corpus_path) != corpus_manifest["output"]["sha256"]:
        raise ValueError("Debug corpus SHA256 does not match its Manifest.")

    raw_manifest_path = PROJECT_ROOT / corpus_manifest["sources"]["raw_manifest"]
    if _file_sha256(raw_manifest_path) != corpus_manifest["sources"][
        "raw_manifest_sha256"
    ]:
        raise ValueError("Raw Manifest SHA256 does not match Corpus Manifest.")
    raw_manifest = _load_json_object(raw_manifest_path)

    corpus_record = _load_corpus_record(corpus_path, sample_id)
    selected_sample_id = corpus_record.get("sample_id")
    documents = corpus_record.get("documents")
    if not isinstance(selected_sample_id, str) or not selected_sample_id:
        raise ValueError("Corpus record must contain a non-empty sample_id.")
    if not isinstance(documents, list) or not documents:
        raise ValueError("Corpus record must contain a non-empty document list.")

    parquet_paths = _train_paths(raw_manifest)
    question = _load_question(selected_sample_id, parquet_paths)
    return selected_sample_id, question, documents, parquet_paths


def main(
    *,
    sample_id: str | None,
    top_k: int,
    max_new_tokens: int,
    validate_only: bool,
) -> None:
    """先完成无Gold Fixed RAG生成，再独立连接Gold进行单样本评价。"""
    config = FixedRAGConfig(top_k=top_k, max_new_tokens=max_new_tokens)
    selected_sample_id, question, documents, parquet_paths = _prepare_sample(
        sample_id
    )
    index = BM25Index(documents)

    if validate_only:
        preview = index.search(question, top_k=config.top_k)
        print(f"sample_id={selected_sample_id}")
        print(f"question={question!r}")
        print(f"candidate_document_count={len(documents)}")
        print(f"top_k={config.top_k}")
        print(
            "preview_retrieved_titles="
            f"{[result['document']['title'] for result in preview]}"
        )
        print("gold_loaded_before_generation=False")
        print("fixed_rag_single_sample_preflight=PASS")
        return

    # 生成阶段：Qwen只能访问Question和无标签Context，Gold尚未从Parquet读取。
    generator = QwenGenerator.from_pretrained()
    prediction = run_fixed_rag(
        selected_sample_id,
        question,
        index,
        generator,
        config=config,
    )

    # 评估阶段：模型生成已经结束，现在才读取Gold并计算答案/检索覆盖指标。
    gold_answer, gold_evidence = _load_gold_after_generation(
        selected_sample_id,
        parquet_paths,
    )
    answer_for_metrics = prediction.predicted_answer or ""
    answer_em = exact_match_score(answer_for_metrics, gold_answer)
    answer_f1, answer_precision, answer_recall = answer_f1_score(
        answer_for_metrics,
        gold_answer,
    )

    documents_by_id = {document["doc_id"]: document for document in documents}
    retrieved_documents = [
        documents_by_id[document.doc_id]
        for document in prediction.observation.documents
    ]
    retrieval = retrieval_scores(retrieved_documents, gold_evidence)

    print(f"sample_id={selected_sample_id}")
    print(f"question={question!r}")
    print(f"cuda_visible_devices={os.environ.get('CUDA_VISIBLE_DEVICES', '(unset)')}")
    print("method=fixed_rag")
    print(f"model_id={config.model_id}")
    print(f"model_revision={config.model_revision}")
    print(f"prompt_version={config.prompt_version}")
    print(f"top_k={config.top_k}")
    print(f"candidate_document_count={len(documents)}")
    print(f"search_call_count={prediction.search_call_count}")
    print(f"retrieval_query={prediction.observation.query!r}")
    print(
        "retrieved_titles="
        f"{[document.title for document in prediction.observation.documents]}"
    )
    print(f"retrieved_document_count={prediction.retrieved_document_count}")
    print(f"retrieved_sentence_count={prediction.retrieved_sentence_count}")
    print(f"gold_evidence_count={len(gold_evidence)}")
    print(f"document_recall={retrieval.document_recall:.6f}")
    print(f"evidence_coverage={retrieval.evidence_coverage:.6f}")
    print(
        "all_gold_documents_retrieved="
        f"{retrieval.all_gold_documents_retrieved}"
    )
    print(f"all_gold_evidence_covered={retrieval.all_gold_evidence_covered}")
    print(f"raw_output={prediction.raw_output!r}")
    print(f"predicted_answer={prediction.predicted_answer!r}")
    print(f"normalized_answer={prediction.normalized_answer!r}")
    print(f"prediction_error_code={prediction.error_code}")
    print(
        "retrieved_context_token_count="
        f"{prediction.retrieved_context_token_count}"
    )
    print(f"input_token_count={prediction.input_token_count}")
    print(f"generated_token_count={prediction.generated_token_count}")
    print(f"total_token_count={prediction.total_token_count}")
    print(f"reached_generation_limit={prediction.reached_generation_limit}")
    print(f"gold_answer={gold_answer!r}")
    print(f"answer_em={int(answer_em)}")
    print(f"answer_f1={answer_f1:.6f}")
    print(f"answer_precision={answer_precision:.6f}")
    print(f"answer_recall={answer_recall:.6f}")
    print("gold_loaded_only_after_generation=True")
    print("fixed_rag_single_sample_smoke_test=PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run one real BM25 + Qwen Fixed RAG prediction.",
    )
    parser.add_argument(
        "--sample-id",
        help="HotpotQA Debug sample ID; defaults to the first fixed sample.",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate data and retrieval without loading Qwen or reading Gold.",
    )
    arguments = parser.parse_args()
    main(
        sample_id=arguments.sample_id,
        top_k=arguments.top_k,
        max_new_tokens=arguments.max_new_tokens,
        validate_only=arguments.validate_only,
    )
