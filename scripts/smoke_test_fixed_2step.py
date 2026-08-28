"""预检或真实运行一条固定HotpotQA Debug Fixed 2-Step样本。"""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from budgetrag.agents.qwen import QwenGenerator
from budgetrag.baselines.fixed_2step import (
    Fixed2StepConfig,
    render_fixed_2step_query_messages,
    run_fixed_2step,
)
from budgetrag.baselines.fixed_2step_jsonl import (
    iter_fixed_2step_results_jsonl,
    write_fixed_2step_results_jsonl,
)
from budgetrag.evaluation.answer_metrics import answer_f1_score, exact_match_score
from budgetrag.evaluation.evidence_metrics import EvidenceId
from budgetrag.evaluation.retrieval_metrics import retrieval_scores
from budgetrag.environment.actions import SearchAction
from budgetrag.environment.observation import build_search_observation
from budgetrag.retrieval.bm25 import BM25Index
from budgetrag.retrieval.corpus import DocumentRecord


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_MANIFEST_PATH = (
    PROJECT_ROOT / "data/manifests/hotpotqa_debug_corpus_v1.json"
)
DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs/baselines/fixed_2step_single_sample_smoke/predictions.jsonl"
)


def _load_json_object(path: Path) -> dict[str, Any]:
    """读取顶层JSON对象，防止在错误Manifest结构上继续运行。"""
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _file_sha256(path: Path) -> str:
    """流式计算摘要，用Manifest确认数据文件没有被静默替换。"""
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_corpus_record(
    corpus_path: Path,
    sample_id: str | None,
) -> dict[str, Any]:
    """从无标签Debug JSONL读取指定样本，未指定时返回固定第一条。"""
    with corpus_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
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
    """根据固定Raw Manifest定位Train Parquet并检查文件存在。"""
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
    """生成前只读取Question列，不让Gold进入预检的数据流。"""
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
    """预测落盘并严格回读后，才读取答案和Supporting Facts。"""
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
                try:
                    gold_evidence = tuple(zip(titles, sentence_ids, strict=True))
                except ValueError as error:
                    raise ValueError(
                        f"Sample {sample_id} has mismatched Supporting Facts."
                    ) from error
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
    """核对Manifest和无标签语料，只返回Query阶段需要的数据。"""
    corpus_manifest = _load_json_object(CORPUS_MANIFEST_PATH)
    corpus_metadata = corpus_manifest["corpus"]
    if corpus_metadata.get("contains_gold_labels") is not False:
        raise ValueError("Debug corpus must declare contains_gold_labels=false.")
    if corpus_metadata.get("contains_answer") is not False:
        raise ValueError("Debug corpus must declare contains_answer=false.")

    corpus_path = PROJECT_ROOT / corpus_manifest["output"]["path"]
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Debug corpus does not exist: {corpus_path}")
    if corpus_path.stat().st_size != corpus_manifest["output"]["size_bytes"]:
        raise ValueError("Debug corpus size does not match its Manifest.")
    if _file_sha256(corpus_path) != corpus_manifest["output"]["sha256"]:
        raise ValueError("Debug corpus SHA256 does not match its Manifest.")

    sources = corpus_manifest["sources"]
    raw_manifest_path = PROJECT_ROOT / sources["raw_manifest"]
    split_manifest_path = PROJECT_ROOT / sources["split_manifest"]
    if _file_sha256(raw_manifest_path) != sources["raw_manifest_sha256"]:
        raise ValueError("Raw Manifest SHA256 does not match Corpus Manifest.")
    if _file_sha256(split_manifest_path) != sources["split_manifest_sha256"]:
        raise ValueError("Split Manifest SHA256 does not match Corpus Manifest.")

    raw_manifest = _load_json_object(raw_manifest_path)
    split_manifest = _load_json_object(split_manifest_path)
    corpus_record = _load_corpus_record(corpus_path, sample_id)
    selected_sample_id = corpus_record.get("sample_id")
    documents = corpus_record.get("documents")
    if not isinstance(selected_sample_id, str) or not selected_sample_id:
        raise ValueError("Corpus record must contain a non-empty sample_id.")
    if selected_sample_id not in split_manifest["splits"]["debug"]["ids"]:
        raise ValueError("Corpus sample must belong to the fixed Debug split.")
    if not isinstance(documents, list) or not documents:
        raise ValueError("Corpus record must contain a non-empty document list.")

    parquet_paths = _train_paths(raw_manifest)
    question = _load_question(selected_sample_id, parquet_paths)
    return selected_sample_id, question, documents, parquet_paths


def _resolve_output_path(output_path: Path) -> Path:
    """相对输出路径统一按仓库根目录解释，避免受启动目录影响。"""
    if output_path.is_absolute():
        return output_path
    return PROJECT_ROOT / output_path


def main(
    *,
    sample_id: str | None,
    top_k: int,
    query_max_new_tokens: int,
    answer_max_new_tokens: int,
    validate_only: bool,
    output_path: Path,
) -> None:
    """预检或运行两次生成；Gold只在无标签结果严格回读后加入。"""
    config = Fixed2StepConfig(
        top_k=top_k,
        query_max_new_tokens=query_max_new_tokens,
        answer_max_new_tokens=answer_max_new_tokens,
    )
    selected_sample_id, question, documents, parquet_paths = _prepare_sample(
        sample_id
    )
    index = BM25Index(documents)

    if validate_only:
        # 预览只存在于无GPU分支；真实模式由run_fixed_2step独占检索调用。
        first_results = index.search(question, top_k=config.top_k)
        first_observation = build_search_observation(
            SearchAction(question),
            first_results,
        )
        query_messages = render_fixed_2step_query_messages(
            question,
            first_observation,
        )
        print(f"sample_id={selected_sample_id}")
        print(f"question={question!r}")
        print("method=fixed_2step_rag")
        print(f"candidate_document_count={len(documents)}")
        print(f"top_k={config.top_k}")
        print(f"query_max_new_tokens={config.query_max_new_tokens}")
        print(f"answer_max_new_tokens={config.answer_max_new_tokens}")
        print(f"query_prompt_version={config.query_prompt_version}")
        print(f"answer_prompt_version={config.answer_prompt_version}")
        print(f"first_search_query={first_observation.query!r}")
        print(
            "first_retrieved_titles="
            f"{[document.title for document in first_observation.documents]}"
        )
        print(
            "query_message_roles="
            f"{[message['role'] for message in query_messages]}"
        )
        print("gold_loaded_before_generation=False")
        print("output_written=False")
        print("fixed_2step_single_sample_preflight=PASS")
        return

    # 两次生成共用同一模型实例；run_fixed_2step的函数签名无法接收Gold。
    generator = QwenGenerator.from_pretrained(
        model_id=config.model_id,
        model_revision=config.model_revision,
    )
    prediction = run_fixed_2step(
        selected_sample_id,
        question,
        index,
        generator,
        config=config,
    )

    # 先把无Gold预测持久化并严格恢复，再允许评估层读取Gold。
    resolved_output_path = _resolve_output_path(output_path)
    resolved_output_path.parent.mkdir(parents=True, exist_ok=True)
    write_fixed_2step_results_jsonl(resolved_output_path, (prediction,))
    restored_results = tuple(
        iter_fixed_2step_results_jsonl(resolved_output_path)
    )
    if restored_results != (prediction,):
        raise RuntimeError("strict Fixed 2-Step result reload did not round-trip.")
    restored = restored_results[0]

    gold_answer, gold_evidence = _load_gold_after_generation(
        selected_sample_id,
        parquet_paths,
    )
    answer_for_metrics = restored.predicted_answer or ""
    answer_em = exact_match_score(answer_for_metrics, gold_answer)
    answer_f1, answer_precision, answer_recall = answer_f1_score(
        answer_for_metrics,
        gold_answer,
    )

    # 最终Reader看到合并去重Context；若Query阶段失败，则只评价已发生的首次检索。
    if restored.merged_context is None:
        observed_documents = restored.first_observation.documents
    else:
        observed_documents = tuple(
            item.document for item in restored.merged_context.documents
        )
    documents_by_id = {document["doc_id"]: document for document in documents}
    retrieved_documents = [
        documents_by_id[document.doc_id] for document in observed_documents
    ]
    retrieval = retrieval_scores(retrieved_documents, gold_evidence)

    second_query = (
        restored.second_query_action.query
        if restored.second_query_action is not None
        else None
    )
    second_titles = (
        [document.title for document in restored.second_observation.documents]
        if restored.second_observation is not None
        else []
    )
    merged_titles = [document["title"] for document in retrieved_documents]
    print(f"sample_id={selected_sample_id}")
    print(f"question={question!r}")
    print(f"cuda_visible_devices={os.environ.get('CUDA_VISIBLE_DEVICES', '(unset)')}")
    print("method=fixed_2step_rag")
    print(f"model_id={config.model_id}")
    print(f"model_revision={config.model_revision}")
    print(f"top_k={config.top_k}")
    print(f"query_prompt_version={config.query_prompt_version}")
    print(f"answer_prompt_version={config.answer_prompt_version}")
    print(f"first_search_query={restored.first_observation.query!r}")
    print(
        "first_retrieved_titles="
        f"{[document.title for document in restored.first_observation.documents]}"
    )
    print(f"second_query_raw_output={restored.second_query_raw_output!r}")
    print(f"second_query={second_query!r}")
    print(f"second_query_parse_error={restored.second_query_parse_error}")
    print(f"second_retrieved_titles={second_titles}")
    print(f"merged_retrieved_titles={merged_titles}")
    print(f"duplicate_query={restored.is_duplicate_query}")
    print(f"duplicate_document_count={restored.duplicate_document_count}")
    print(f"search_call_count={restored.search_call_count}")
    print(f"raw_answer_output={restored.answer_raw_output!r}")
    print(f"predicted_answer={restored.predicted_answer!r}")
    print(f"normalized_answer={restored.normalized_answer!r}")
    print(f"prediction_error_code={restored.error_code}")
    print(f"prediction_error_message={restored.error_message!r}")
    print(f"first_context_token_count={restored.first_context_token_count}")
    print(f"final_context_token_count={restored.final_context_token_count}")
    print(f"query_input_token_count={restored.query_input_token_count}")
    print(f"query_generated_token_count={restored.query_generated_token_count}")
    print(f"answer_input_token_count={restored.answer_input_token_count}")
    print(f"answer_generated_token_count={restored.answer_generated_token_count}")
    print(f"total_token_count={restored.total_token_count}")
    print(f"gold_answer={gold_answer!r}")
    print(f"gold_evidence_count={len(gold_evidence)}")
    print(f"answer_em={int(answer_em)}")
    print(f"answer_f1={answer_f1:.6f}")
    print(f"answer_precision={answer_precision:.6f}")
    print(f"answer_recall={answer_recall:.6f}")
    print(f"document_recall={retrieval.document_recall:.6f}")
    print(f"evidence_coverage={retrieval.evidence_coverage:.6f}")
    print(
        "all_gold_documents_retrieved="
        f"{retrieval.all_gold_documents_retrieved}"
    )
    print(f"all_gold_evidence_covered={retrieval.all_gold_evidence_covered}")
    print(f"predictions_path={resolved_output_path}")
    print("prediction_strict_reload=True")
    print("gold_loaded_only_after_prediction_persisted=True")
    print("fixed_2step_single_sample_smoke_test=PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preflight one HotpotQA Debug Fixed 2-Step sample.",
    )
    parser.add_argument(
        "--sample-id",
        help="HotpotQA Debug sample ID; defaults to the first fixed sample.",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--query-max-new-tokens", type=int, default=64)
    parser.add_argument("--answer-max-new-tokens", type=int, default=64)
    parser.add_argument(
        "--output-path",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="无Gold预测JSONL路径；相对路径按仓库根目录解释。",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="只验证Manifest、无标签数据、第一次检索和Query Prompt。",
    )
    arguments = parser.parse_args()
    main(
        sample_id=arguments.sample_id,
        top_k=arguments.top_k,
        query_max_new_tokens=arguments.query_max_new_tokens,
        answer_max_new_tokens=arguments.answer_max_new_tokens,
        validate_only=arguments.validate_only,
        output_path=arguments.output_path,
    )
