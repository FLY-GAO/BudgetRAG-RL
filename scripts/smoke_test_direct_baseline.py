"""用一条固定HotpotQA Debug样本验收真实Direct LLM及Answer指标。"""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from budgetrag.agents.qwen import QwenGenerator
from budgetrag.baselines.direct import DirectBaselineConfig, run_direct_baseline
from budgetrag.evaluation.answer_metrics import answer_f1_score, exact_match_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_MANIFEST_PATH = (
    PROJECT_ROOT / "data/manifests/hotpotqa_distractor_1908d6af.json"
)
SPLIT_MANIFEST_PATH = (
    PROJECT_ROOT / "data/manifests/hotpotqa_distractor_splits_v1.json"
)


def _load_json_object(path: Path) -> dict[str, Any]:
    """读取顶层JSON对象，避免在错误Manifest结构上继续运行。"""
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _file_sha256(path: Path) -> str:
    """计算Manifest摘要，确认数据划分引用的是当前固定来源。"""
    digest = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _select_debug_sample_id(
    split_manifest: dict[str, Any],
    requested_sample_id: str | None,
) -> str:
    """默认选择固定Debug第一条，并拒绝Debug划分之外的样本。"""
    debug_ids = split_manifest["splits"]["debug"]["ids"]
    if not isinstance(debug_ids, list) or not debug_ids:
        raise ValueError("Debug split must contain sample IDs.")
    if requested_sample_id is None:
        return debug_ids[0]
    if requested_sample_id not in debug_ids:
        raise ValueError(
            f"Sample ID is not present in the fixed Debug split: "
            f"{requested_sample_id}"
        )
    return requested_sample_id


def _load_question_and_gold(
    sample_id: str,
    raw_manifest: dict[str, Any],
) -> tuple[str, str]:
    """按ID读取Question和Gold；不读取Context或Supporting Facts。

    Gold只由本脚本在模型生成结束后交给Answer指标。核心Direct函数只接收
    Question，因此即使本函数同时返回两者，也无法把Gold误传进Prompt。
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
            columns=["id", "question", "answer"],
            batch_size=1024,
        ):
            for sample in batch.to_pylist():
                if sample["id"] != sample_id:
                    continue
                question = sample["question"]
                gold_answer = sample["answer"]
                if not isinstance(question, str) or not question.strip():
                    raise ValueError(f"Sample {sample_id} has no valid question.")
                if not isinstance(gold_answer, str) or not gold_answer.strip():
                    raise ValueError(f"Sample {sample_id} has no valid Gold answer.")
                return question.strip(), gold_answer.strip()
    raise ValueError(f"Sample ID is missing from Train Parquet: {sample_id}")


def main(*, sample_id: str | None, max_new_tokens: int) -> None:
    """先运行Question-only Direct预测，再在独立评估阶段连接Gold。"""
    raw_manifest = _load_json_object(RAW_MANIFEST_PATH)
    split_manifest = _load_json_object(SPLIT_MANIFEST_PATH)
    if _file_sha256(RAW_MANIFEST_PATH) != split_manifest["source_manifest_sha256"]:
        raise ValueError("Raw Manifest SHA256 does not match Split Manifest.")

    selected_sample_id = _select_debug_sample_id(split_manifest, sample_id)
    question, gold_answer = _load_question_and_gold(
        selected_sample_id,
        raw_manifest,
    )

    # 生成阶段：这里只有Question进入Direct函数；Gold仍留在脚本评估层。
    config = DirectBaselineConfig(max_new_tokens=max_new_tokens)
    generator = QwenGenerator.from_pretrained()
    prediction = run_direct_baseline(
        selected_sample_id,
        question,
        generator,
        config=config,
    )

    # 评估阶段：生成已经结束，此处才把预测与Gold交给M1答案指标。
    answer_for_metrics = prediction.predicted_answer or ""
    answer_em = exact_match_score(answer_for_metrics, gold_answer)
    answer_f1, answer_precision, answer_recall = answer_f1_score(
        answer_for_metrics,
        gold_answer,
    )

    print(f"sample_id={selected_sample_id}")
    print(f"question={question!r}")
    print(f"cuda_visible_devices={os.environ.get('CUDA_VISIBLE_DEVICES', '(unset)')}")
    print(f"method=direct_llm")
    print(f"model_id={config.model_id}")
    print(f"model_revision={config.model_revision}")
    print(f"prompt_version={config.prompt_version}")
    print(f"raw_output={prediction.raw_output!r}")
    print(f"predicted_answer={prediction.predicted_answer!r}")
    print(f"normalized_answer={prediction.normalized_answer!r}")
    print(f"prediction_error_code={prediction.error_code}")
    print(f"input_token_count={prediction.input_token_count}")
    print(f"generated_token_count={prediction.generated_token_count}")
    print(f"total_token_count={prediction.total_token_count}")
    print(f"gold_answer={gold_answer!r}")
    print(f"answer_em={int(answer_em)}")
    print(f"answer_f1={answer_f1:.6f}")
    print(f"answer_precision={answer_precision:.6f}")
    print(f"answer_recall={answer_recall:.6f}")
    print("direct_baseline_single_sample_smoke_test=PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run one real Question-only Direct LLM prediction.",
    )
    parser.add_argument(
        "--sample-id",
        help="HotpotQA Debug sample ID; defaults to the first fixed sample.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=64)
    arguments = parser.parse_args()
    main(
        sample_id=arguments.sample_id,
        max_new_tokens=arguments.max_new_tokens,
    )
