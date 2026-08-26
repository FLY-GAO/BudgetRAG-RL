"""把真实Qwen接入M3，验收可配置一步或多步的模型驱动闭环。"""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from budgetrag.agents.qwen import QwenGenerator
from budgetrag.agents.runner import run_agent_loop
from budgetrag.environment.episode import EpisodeState
from budgetrag.retrieval.bm25 import BM25Index
from budgetrag.trajectories.schema import Trajectory


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_MANIFEST_PATH = (
    PROJECT_ROOT / "data/manifests/hotpotqa_debug_corpus_v1.json"
)


def _load_json_object(path: Path) -> dict[str, Any]:
    """读取顶层JSON对象，避免后续在错误结构上继续运行。"""
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _file_sha256(path: Path) -> str:
    """流式计算文件摘要，用Manifest确认本次使用的是固定Debug语料。"""
    digest = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_corpus_record(
    corpus_path: Path,
    sample_id: str | None,
) -> dict[str, Any]:
    """读取指定样本；未指定ID时使用固定JSONL中的第一条样本。"""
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


def _load_question(
    sample_id: str,
    raw_manifest: dict[str, Any],
) -> str:
    """从固定Train Parquet读取问题，不读取Answer或Supporting Facts。

    Retriever语料刻意不保存Question，因此这里依靠sample_id把问题和无标签
    Context重新连接。只请求``id``和``question``两列，可以从数据入口上防止
    Gold Answer与Supporting Facts进入Agent决策链。
    """
    raw_root = PROJECT_ROOT / raw_manifest["storage"]["raw_root"]
    train_paths = [
        raw_root / file_info["path"]
        for file_info in raw_manifest["splits"]["train"]["files"]
    ]
    missing_paths = [path for path in train_paths if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(f"Missing Train Parquet files: {missing_paths}")

    for parquet_path in train_paths:
        parquet_file = pq.ParquetFile(parquet_path)
        for batch in parquet_file.iter_batches(
            columns=["id", "question"],
            batch_size=1024,
        ):
            for sample in batch.to_pylist():
                if sample["id"] == sample_id:
                    question = sample["question"]
                    if not isinstance(question, str) or not question.strip():
                        raise ValueError(f"Sample {sample_id} has no valid question.")
                    return question.strip()
    raise ValueError(f"Sample ID is missing from Train Parquet: {sample_id}")


def main(
    *,
    sample_id: str | None,
    top_k: int,
    max_search_calls: int,
    max_steps: int,
    max_new_tokens: int,
) -> None:
    """执行真实Qwen与Environment的一步或多步完整交互。"""
    corpus_manifest = _load_json_object(CORPUS_MANIFEST_PATH)
    corpus_path = PROJECT_ROOT / corpus_manifest["output"]["path"]
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Debug corpus does not exist: {corpus_path}")
    if corpus_path.stat().st_size != corpus_manifest["output"]["size_bytes"]:
        raise ValueError("Debug corpus size does not match its Manifest.")
    if _file_sha256(corpus_path) != corpus_manifest["output"]["sha256"]:
        raise ValueError("Debug corpus SHA256 does not match its Manifest.")

    corpus_record = _load_corpus_record(corpus_path, sample_id)
    selected_sample_id = corpus_record.get("sample_id")
    documents = corpus_record.get("documents")
    if not isinstance(selected_sample_id, str) or not selected_sample_id:
        raise ValueError("Corpus record must contain a non-empty sample_id.")
    if not isinstance(documents, list) or not documents:
        raise ValueError("Corpus record must contain a non-empty document list.")

    raw_manifest_path = PROJECT_ROOT / corpus_manifest["sources"]["raw_manifest"]
    raw_manifest = _load_json_object(raw_manifest_path)
    question = _load_question(selected_sample_id, raw_manifest)

    # M2提供该题的BM25检索环境，M3提供状态和Trajectory；这里不重复实现它们。
    index = BM25Index(documents)
    initial_state = EpisodeState.start(question, max_search_calls)
    trajectory = Trajectory(selected_sample_id, top_k, initial_state)

    # 物理GPU由进程外CUDA_VISIBLE_DEVICES决定；同一Qwen实例供全部步骤复用。
    generator = QwenGenerator.from_pretrained()
    loop_result = run_agent_loop(
        trajectory,
        index,
        generator,
        max_steps=max_steps,
        max_new_tokens=max_new_tokens,
    )

    print(f"sample_id={selected_sample_id}")
    print(f"question={question!r}")
    print(f"cuda_visible_devices={os.environ.get('CUDA_VISIBLE_DEVICES', '(unset)')}")
    for step_number, (generation, step) in enumerate(
        zip(
            loop_result.generations,
            loop_result.trajectory.steps,
            strict=True,
        ),
        start=1,
    ):
        prefix = f"step_{step_number}"
        print(f"{prefix}_input_token_count={generation.input_token_count}")
        print(f"{prefix}_generated_token_count={generation.generated_token_count}")
        print(f"{prefix}_raw_action={generation.raw_text!r}")
        print(f"{prefix}_outcome={step.outcome.value}")
        print(
            f"{prefix}_parsed_action="
            f"{step.action.to_payload() if step.action is not None else None}"
        )
        print(f"{prefix}_error_code={step.error_code}")
        if step.observation is not None:
            retrieved_titles = [
                document.title for document in step.observation.documents
            ]
            evidence_count = len(step.observation.evidence_ids)
        else:
            retrieved_titles = []
            evidence_count = 0
        print(f"{prefix}_retrieved_titles={retrieved_titles}")
        print(f"{prefix}_visible_evidence_count={evidence_count}")
        print(f"{prefix}_search_calls_used={step.next_state.search_calls_used}")
        print(
            f"{prefix}_remaining_search_budget="
            f"{step.next_state.remaining_search_budget}"
        )
        print(f"{prefix}_terminated={step.next_state.is_terminated}")

    final_state = loop_result.trajectory.current_state
    print(f"trajectory_step_count={len(loop_result.trajectory.steps)}")
    print(f"runner_stop_reason={loop_result.stop_reason.value}")
    print(f"total_input_tokens={loop_result.total_input_tokens}")
    print(f"total_generated_tokens={loop_result.total_generated_tokens}")
    print(f"total_tokens={loop_result.total_tokens}")
    print(f"search_calls_used={final_state.search_calls_used}")
    print(
        "remaining_search_budget="
        f"{final_state.remaining_search_budget}"
    )
    print(
        "termination_reason="
        f"{final_state.termination_reason.value if final_state.termination_reason else None}"
    )
    print(f"final_answer={final_state.final_answer!r}")
    print(f"cited_evidence={list(final_state.cited_evidence)}")
    print("model_agent_loop_smoke_test=PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run a real Qwen agent through the M3 environment.",
    )
    parser.add_argument(
        "--sample-id",
        help="HotpotQA Debug sample ID; defaults to the first fixed sample.",
    )
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--max-search-calls", type=int, default=3)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=1,
        help="Maximum model actions; use 1 to preserve the single-step smoke test.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    arguments = parser.parse_args()
    main(
        sample_id=arguments.sample_id,
        top_k=arguments.top_k,
        max_search_calls=arguments.max_search_calls,
        max_steps=arguments.max_steps,
        max_new_tokens=arguments.max_new_tokens,
    )
