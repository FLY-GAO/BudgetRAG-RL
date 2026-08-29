"""只读预检或显式发布固定HotpotQA Train前缀的启发式SFT轨迹。"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from budgetrag.agents.qwen import DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION
from budgetrag.baselines.react import REACT_PROMPT_VERSION
from budgetrag.datasets.splits import create_split_ids
from budgetrag.retrieval.corpus import build_sample_documents
from budgetrag.training.heuristic_builder import HEURISTIC_BUILDER_NAME
from budgetrag.training.sft_batch import (
    HeuristicSFTBatchInput,
    SFT_V1_MAX_LENGTH,
    SFT_V1_TOP_K,
    build_heuristic_sft_batch,
    summarize_heuristic_sft_batch,
)
from budgetrag.training.sft_jsonl import (
    iter_sft_trajectories_jsonl,
    write_sft_trajectories_jsonl,
)
from budgetrag.training.sft_schema import SFTSource, SFTSplit
from budgetrag.training.sft_tokenization import ChatTemplateTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_MANIFEST_PATH = Path("data/manifests/hotpotqa_distractor_1908d6af.json")
SPLIT_MANIFEST_PATH = Path("data/manifests/hotpotqa_distractor_splits_v1.json")


@dataclass(frozen=True, slots=True)
class PreparedHeuristicSFTPreflight:
    """保存完成数据边界核验后的真实Train输入和来源摘要。"""

    inputs: tuple[HeuristicSFTBatchInput, ...]
    project_train_size: int
    raw_manifest_sha256: str
    split_manifest_sha256: str


def _load_json_object(path: Path) -> dict[str, Any]:
    """读取顶层必须为对象的UTF-8 JSON。"""
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _file_sha256(path: Path) -> str:
    """分块计算文件摘要，避免把大型Parquet一次读入内存。"""
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_project_path(project_root: Path, relative_path: object) -> Path:
    """只接受仓库内相对路径，防止Manifest意外跳出项目目录。"""
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ValueError("Manifest path must be a non-empty string.")
    relative = Path(relative_path)
    if relative.is_absolute():
        raise ValueError("Manifest path must be relative to project root.")
    candidate = (project_root / relative).resolve()
    try:
        candidate.relative_to(project_root.resolve())
    except ValueError as error:
        raise ValueError(f"Manifest path escapes project root: {relative_path}") from error
    return candidate


def _resolve_output_path(project_root: Path, output_path: str | Path) -> Path:
    """把JSONL输出限制在``data/processed``并要求父目录已存在。"""
    if not isinstance(output_path, (str, Path)):
        raise TypeError("output_path must be a string or Path.")
    relative = Path(output_path)
    if relative.is_absolute():
        raise ValueError("output_path must be relative to project root.")
    if relative.suffix.lower() != ".jsonl":
        raise ValueError("output_path must use the .jsonl extension.")
    destination = (project_root / relative).resolve()
    processed_root = (project_root / "data/processed").resolve()
    try:
        destination.relative_to(processed_root)
    except ValueError as error:
        raise ValueError(
            "output_path must stay inside data/processed: "
            f"{output_path}"
        ) from error
    if not destination.parent.is_dir():
        raise FileNotFoundError(
            f"SFT output directory does not exist: {destination.parent}"
        )
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"refusing to overwrite SFT output: {destination}")
    return destination


def _validate_runtime_parameters(top_k: int, max_length: int) -> None:
    """在读取数据和加载Tokenizer前拒绝非法运行参数。"""
    for field_name, value in (
        ("top_k", top_k),
        ("max_length", max_length),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{field_name} must be a positive integer.")


def _resolve_verified_split_files(
    project_root: Path,
    raw_manifest: dict[str, Any],
    split_name: str,
) -> tuple[Path, ...]:
    """定位并按Manifest校验一个官方Split的全部Parquet。"""
    raw_root = _resolve_project_path(
        project_root,
        raw_manifest["storage"]["raw_root"],
    )
    file_infos = raw_manifest["splits"][split_name]["files"]
    paths: list[Path] = []
    for file_info in file_infos:
        path = _resolve_project_path(raw_root, file_info["path"])
        if not path.is_file():
            raise FileNotFoundError(f"Missing {split_name} Parquet: {path}")
        if path.stat().st_size != file_info["size_bytes"]:
            raise ValueError(f"Parquet size mismatch: {path}")
        if _file_sha256(path) != file_info["sha256"]:
            raise ValueError(f"Parquet SHA256 mismatch: {path}")
        paths.append(path)
    if not paths:
        raise ValueError(f"Raw Manifest contains no {split_name} Parquet files.")
    return tuple(paths)


def _read_ids(paths: tuple[Path, ...]) -> list[str]:
    """仅读取ID列，用M1规则重建项目四分法。"""
    table = pq.read_table([str(path) for path in paths], columns=["id"])
    sample_ids = table["id"].to_pylist()
    if any(not isinstance(sample_id, str) or not sample_id for sample_id in sample_ids):
        raise ValueError("Parquet ID column contains an invalid sample ID.")
    return sample_ids


def _hash_id_list(sample_ids: list[str]) -> str:
    """复用Split Manifest声明的字典序逐行ID摘要协议。"""
    canonical = "".join(f"{sample_id}\n" for sample_id in sorted(sample_ids))
    return sha256(canonical.encode("utf-8")).hexdigest()


def _load_selected_samples(
    train_paths: tuple[Path, ...],
    selected_ids: list[str],
) -> dict[str, dict[str, Any]]:
    """扫描官方Train，只保留固定前缀需要的完整字段。"""
    requested = set(selected_ids)
    samples: dict[str, dict[str, Any]] = {}
    columns = ["id", "question", "answer", "supporting_facts", "context"]
    for path in train_paths:
        parquet_file = pq.ParquetFile(path)
        for batch in parquet_file.iter_batches(columns=columns, batch_size=1024):
            for sample in batch.to_pylist():
                sample_id = sample["id"]
                if sample_id not in requested:
                    continue
                if sample_id in samples:
                    raise ValueError(f"Duplicate selected sample ID: {sample_id}")
                samples[sample_id] = sample
    missing = [sample_id for sample_id in selected_ids if sample_id not in samples]
    if missing:
        raise ValueError(f"Selected Train IDs are missing from Parquet: {missing}")
    return samples


def prepare_preflight_inputs(
    *,
    project_root: Path = PROJECT_ROOT,
    sample_count: int = 10,
) -> PreparedHeuristicSFTPreflight:
    """验证数据版本和Split边界，再构建固定Train前缀输入。"""
    if isinstance(sample_count, bool) or not isinstance(sample_count, int) or sample_count <= 0:
        raise ValueError("sample_count must be a positive integer.")
    project_root = project_root.resolve()
    raw_manifest_path = project_root / RAW_MANIFEST_PATH
    split_manifest_path = project_root / SPLIT_MANIFEST_PATH
    raw_manifest = _load_json_object(raw_manifest_path)
    split_manifest = _load_json_object(split_manifest_path)
    raw_manifest_hash = _file_sha256(raw_manifest_path)
    split_manifest_hash = _file_sha256(split_manifest_path)
    if split_manifest["source_manifest"] != RAW_MANIFEST_PATH.as_posix():
        raise ValueError("Split Manifest points to an unexpected source Manifest.")
    if split_manifest["source_manifest_sha256"] != raw_manifest_hash:
        raise ValueError("Split Manifest source SHA256 does not match Raw Manifest.")

    train_paths = _resolve_verified_split_files(project_root, raw_manifest, "train")
    official_validation_paths = _resolve_verified_split_files(
        project_root,
        raw_manifest,
        "validation",
    )
    algorithm = split_manifest["algorithm"]
    split_ids = create_split_ids(
        _read_ids(train_paths),
        _read_ids(official_validation_paths),
        namespace=algorithm["namespace"],
        debug_size=algorithm["debug_size"],
        validation_size=algorithm["validation_size"],
    )
    for split_name in ("debug", "train", "validation", "test"):
        expected = split_manifest["splits"][split_name]
        actual_ids = split_ids[split_name]
        if len(actual_ids) != expected["num_rows"]:
            raise ValueError(f"Reconstructed {split_name} size does not match Manifest.")
        if _hash_id_list(actual_ids) != expected["ids_sha256"]:
            raise ValueError(f"Reconstructed {split_name} IDs do not match Manifest.")
    if sample_count > len(split_ids["train"]):
        raise ValueError("sample_count exceeds the project Train split size.")

    selected_ids = split_ids["train"][:sample_count]
    samples = _load_selected_samples(train_paths, selected_ids)
    data_revision = raw_manifest["dataset"]["revision"]
    inputs: list[HeuristicSFTBatchInput] = []
    for sample_id in selected_ids:
        sample = samples[sample_id]
        supporting_facts = sample["supporting_facts"]
        gold_evidence = tuple(
            zip(
                supporting_facts["title"],
                supporting_facts["sent_id"],
                strict=True,
            )
        )
        context = sample["context"]
        documents = tuple(
            build_sample_documents(context["title"], context["sentences"])
        )
        inputs.append(
            HeuristicSFTBatchInput(
                source=SFTSource(
                    sample_id=sample_id,
                    split=SFTSplit.TRAIN,
                    builder=HEURISTIC_BUILDER_NAME,
                    data_revision=data_revision,
                    prompt_version=REACT_PROMPT_VERSION,
                ),
                question=sample["question"],
                gold_answer=sample["answer"],
                gold_evidence=gold_evidence,
                documents=documents,
            )
        )
    return PreparedHeuristicSFTPreflight(
        inputs=tuple(inputs),
        project_train_size=len(split_ids["train"]),
        raw_manifest_sha256=raw_manifest_hash,
        split_manifest_sha256=split_manifest_hash,
    )


def run_preflight(
    *,
    project_root: Path = PROJECT_ROOT,
    sample_count: int = 10,
    top_k: int = SFT_V1_TOP_K,
    max_length: int = SFT_V1_MAX_LENGTH,
    tokenizer_factory: Callable[..., ChatTemplateTokenizer] = AutoTokenizer.from_pretrained,
) -> dict[str, object]:
    """加载固定Tokenizer并返回不写磁盘的真实Train批量摘要。"""
    _validate_runtime_parameters(top_k, max_length)
    prepared = prepare_preflight_inputs(
        project_root=project_root,
        sample_count=sample_count,
    )
    tokenizer = tokenizer_factory(
        DEFAULT_MODEL_ID,
        revision=DEFAULT_MODEL_REVISION,
        local_files_only=True,
    )
    summary = summarize_heuristic_sft_batch(
        prepared.inputs,
        tokenizer=tokenizer,
        top_k=top_k,
        max_length=max_length,
    )
    return {
        "sample_count": len(prepared.inputs),
        "project_train_size": prepared.project_train_size,
        "first_sample_id": prepared.inputs[0].source.sample_id,
        "last_sample_id": prepared.inputs[-1].source.sample_id,
        "top_k": top_k,
        "max_length": max_length,
        "model_id": DEFAULT_MODEL_ID,
        "model_revision": DEFAULT_MODEL_REVISION,
        "prompt_version": REACT_PROMPT_VERSION,
        "raw_manifest_sha256": prepared.raw_manifest_sha256,
        "split_manifest_sha256": prepared.split_manifest_sha256,
        "statistics": summary.to_payload(),
        "output_written": False,
    }


def build_train_dataset(
    *,
    output_path: str | Path,
    project_root: Path = PROJECT_ROOT,
    sample_count: int = 200,
    top_k: int = SFT_V1_TOP_K,
    max_length: int = SFT_V1_MAX_LENGTH,
    tokenizer_factory: Callable[..., ChatTemplateTokenizer] = AutoTokenizer.from_pretrained,
) -> dict[str, object]:
    """构造、暂存、回读并无覆盖发布固定Train前缀轨迹。"""
    project_root = project_root.resolve()
    destination = _resolve_output_path(project_root, output_path)
    _validate_runtime_parameters(top_k, max_length)
    prepared = prepare_preflight_inputs(
        project_root=project_root,
        sample_count=sample_count,
    )
    tokenizer = tokenizer_factory(
        DEFAULT_MODEL_ID,
        revision=DEFAULT_MODEL_REVISION,
        local_files_only=True,
    )
    result = build_heuristic_sft_batch(
        prepared.inputs,
        tokenizer=tokenizer,
        top_k=top_k,
        max_length=max_length,
    )

    # 先发布到同目录暂存路径并严格回读；最终目标直到所有验收通过才出现。
    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".staging",
        delete=False,
    ) as stream:
        staging_path = Path(stream.name)
    try:
        written_count = write_sft_trajectories_jsonl(
            staging_path,
            result.trajectories,
        )
        restored = tuple(
            iter_sft_trajectories_jsonl(
                staging_path,
                expected_split=SFTSplit.TRAIN,
            )
        )
        accepted_count = result.summary.to_payload()["accepted_count"]
        if (
            written_count != len(result.trajectories)
            or written_count != accepted_count
            or restored != result.trajectories
        ):
            raise RuntimeError(
                "published SFT staging data does not match the accepted batch result."
            )

        output_sha256 = _file_sha256(staging_path)
        # 硬链接创建不会覆盖已有路径，补上初始exists检查后的并发竞争保护。
        os.link(staging_path, destination)
    finally:
        staging_path.unlink(missing_ok=True)

    return {
        "sample_count": len(prepared.inputs),
        "project_train_size": prepared.project_train_size,
        "first_sample_id": prepared.inputs[0].source.sample_id,
        "last_sample_id": prepared.inputs[-1].source.sample_id,
        "top_k": top_k,
        "max_length": max_length,
        "model_id": DEFAULT_MODEL_ID,
        "model_revision": DEFAULT_MODEL_REVISION,
        "prompt_version": REACT_PROMPT_VERSION,
        "raw_manifest_sha256": prepared.raw_manifest_sha256,
        "split_manifest_sha256": prepared.split_manifest_sha256,
        "statistics": result.summary.to_payload(),
        "trajectory_count": written_count,
        "output_path": destination.relative_to(project_root).as_posix(),
        "output_sha256": output_sha256,
        "output_written": True,
    }


def main() -> None:
    """默认只读预检；显式指定输出路径时才发布训练轨迹。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample-count",
        type=int,
        help="省略时只读预检使用10条，输出模式使用200条",
    )
    parser.add_argument("--top-k", type=int, default=SFT_V1_TOP_K)
    parser.add_argument("--max-length", type=int, default=SFT_V1_MAX_LENGTH)
    parser.add_argument(
        "--output-path",
        type=Path,
        help="相对仓库根目录的JSONL路径；省略时保持只读预检",
    )
    args = parser.parse_args()
    sample_count = args.sample_count
    if sample_count is None:
        sample_count = 10 if args.output_path is None else 200
    if sample_count <= 0 or args.top_k <= 0 or args.max_length <= 0:
        parser.error("--sample-count, --top-k and --max-length must be positive")
    if args.output_path is None:
        payload = run_preflight(
            sample_count=sample_count,
            top_k=args.top_k,
            max_length=args.max_length,
        )
        pass_marker = "heuristic_sft_train_preflight=PASS"
    else:
        payload = build_train_dataset(
            output_path=args.output_path,
            sample_count=sample_count,
            top_k=args.top_k,
            max_length=args.max_length,
        )
        pass_marker = "heuristic_sft_train_dataset_build=PASS"
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    print(pass_marker)


if __name__ == "__main__":
    main()
