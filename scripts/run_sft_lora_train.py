"""在正式Train/Internal Validation数据上执行可追溯的多卡LoRA SFT。"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from budgetrag.training.lora_trainer import evaluate_mean_loss
from budgetrag.training.sft_collator import SFTDataCollator
from budgetrag.training.sft_dataset import iter_tokenized_sft_dataset
from budgetrag.training.sft_schema import SFTSplit


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = Path("configs/training/sft_lora_train_v1.json")


def _load_json(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain one JSON object.")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_exact_fields(
    value: object,
    expected: set[str],
    location: str,
) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{location} must be an object.")
    if set(value) != expected:
        raise ValueError(
            f"{location} fields mismatch; expected={sorted(expected)}, "
            f"actual={sorted(value)}."
        )
    return value


def _positive_int(value: object, location: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{location} must be a positive integer.")
    return value


def _finite_number(value: object, location: str, *, positive: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{location} must be numeric.")
    normalized = float(value)
    if not torch.isfinite(torch.tensor(normalized)):
        raise ValueError(f"{location} must be finite.")
    if positive and normalized <= 0:
        raise ValueError(f"{location} must be positive.")
    if not positive and normalized < 0:
        raise ValueError(f"{location} must be non-negative.")
    return normalized


def _safe_relative_path(value: object, location: str, prefix: tuple[str, ...]) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{location} must be a non-empty string.")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or path.parts[: len(prefix)] != prefix:
        raise ValueError(f"{location} must stay inside {'/'.join(prefix)}/.")
    return path


def _normalize_commit(value: str) -> str:
    normalized = value.strip().lower()
    if len(normalized) != 40 or any(c not in "0123456789abcdef" for c in normalized):
        raise ValueError("source_git_commit must be a full 40-character Git SHA.")
    return normalized


@dataclass(frozen=True, slots=True)
class SFTTrainSpec:
    """完成严格校验后的正式SFT配置。"""

    path: Path
    payload: dict[str, object]
    model: dict[str, object]
    data: dict[str, object]
    lora: dict[str, object]
    training: dict[str, object]
    output_dir: Path


def load_train_spec(path: Path) -> SFTTrainSpec:
    """校验配置结构和关键数值，避免启动GPU后才发现低级错误。"""
    payload = _require_exact_fields(
        _load_json(path),
        {"schema_version", "run_name", "model", "data", "lora", "training", "output_dir"},
        "config",
    )
    if payload["schema_version"] != 1:
        raise ValueError("config.schema_version must be 1.")
    if not isinstance(payload["run_name"], str) or not payload["run_name"]:
        raise ValueError("config.run_name must be a non-empty string.")
    model = _require_exact_fields(
        payload["model"],
        {"model_id", "model_revision", "dtype", "attention_implementation"},
        "config.model",
    )
    data = _require_exact_fields(
        payload["data"],
        {"train_manifest_path", "validation_manifest_path", "max_length"},
        "config.data",
    )
    lora = _require_exact_fields(
        payload["lora"],
        {"rank", "alpha", "dropout", "bias", "target_modules"},
        "config.lora",
    )
    training = _require_exact_fields(
        payload["training"],
        {
            "num_train_epochs",
            "per_device_train_batch_size",
            "per_device_eval_batch_size",
            "gradient_accumulation_steps",
            "learning_rate",
            "weight_decay",
            "warmup_ratio",
            "lr_scheduler_type",
            "max_grad_norm",
            "logging_steps",
            "seed",
            "expected_world_size",
            "reload_check_example_count",
        },
        "config.training",
    )

    for field in ("model_id", "model_revision", "attention_implementation"):
        if not isinstance(model[field], str) or not model[field]:
            raise ValueError(f"config.model.{field} must be non-empty.")
    if model["dtype"] != "bfloat16":
        raise ValueError("SFT v1 requires model.dtype=bfloat16.")
    _safe_relative_path(data["train_manifest_path"], "train_manifest_path", ("data", "manifests"))
    _safe_relative_path(data["validation_manifest_path"], "validation_manifest_path", ("data", "manifests"))
    _positive_int(data["max_length"], "config.data.max_length")

    _positive_int(lora["rank"], "config.lora.rank")
    _positive_int(lora["alpha"], "config.lora.alpha")
    dropout = _finite_number(lora["dropout"], "config.lora.dropout", positive=False)
    if dropout >= 1:
        raise ValueError("config.lora.dropout must be smaller than 1.")
    if lora["bias"] != "none":
        raise ValueError("SFT v1 requires config.lora.bias=none.")
    targets = lora["target_modules"]
    if not isinstance(targets, list) or not targets or any(
        not isinstance(item, str) or not item for item in targets
    ):
        raise ValueError("config.lora.target_modules must be non-empty strings.")

    _finite_number(training["num_train_epochs"], "num_train_epochs", positive=True)
    for field in (
        "per_device_train_batch_size",
        "per_device_eval_batch_size",
        "gradient_accumulation_steps",
        "logging_steps",
        "expected_world_size",
        "reload_check_example_count",
    ):
        _positive_int(training[field], f"config.training.{field}")
    _finite_number(training["learning_rate"], "learning_rate", positive=True)
    _finite_number(training["weight_decay"], "weight_decay", positive=False)
    warmup_ratio = _finite_number(training["warmup_ratio"], "warmup_ratio", positive=False)
    if warmup_ratio >= 1:
        raise ValueError("config.training.warmup_ratio must be smaller than 1.")
    _finite_number(training["max_grad_norm"], "max_grad_norm", positive=True)
    if not isinstance(training["seed"], int) or isinstance(training["seed"], bool):
        raise TypeError("config.training.seed must be an integer.")
    if training["lr_scheduler_type"] not in {"linear", "cosine"}:
        raise ValueError("lr_scheduler_type must be linear or cosine.")

    output_dir = _safe_relative_path(
        payload["output_dir"],
        "output_dir",
        ("outputs", "training"),
    )
    return SFTTrainSpec(path, payload, model, data, lora, training, output_dir)


@dataclass(frozen=True, slots=True)
class VerifiedDataset:
    """一个由Manifest校验过来源、Split、数量和文件哈希的数据集。"""

    split: SFTSplit
    manifest_path: Path
    manifest_sha256: str
    dataset_path: Path
    dataset_sha256: str
    trajectory_count: int
    decision_example_count: int


def _verify_dataset_manifest(
    project_root: Path,
    manifest_relative: object,
    expected_split: SFTSplit,
    spec: SFTTrainSpec,
) -> VerifiedDataset:
    relative = _safe_relative_path(
        manifest_relative,
        f"{expected_split.value}_manifest_path",
        ("data", "manifests"),
    )
    manifest_path = project_root / relative
    manifest = _load_json(manifest_path)
    sources = manifest.get("sources")
    construction = manifest.get("construction")
    output = manifest.get("output")
    if not all(isinstance(section, dict) for section in (sources, construction, output)):
        raise TypeError(f"SFT Manifest sections are invalid: {manifest_path}")
    assert isinstance(sources, dict)
    assert isinstance(construction, dict)
    assert isinstance(output, dict)
    if sources.get("project_split") != expected_split.value:
        raise ValueError(f"Manifest Split mismatch: {manifest_path}")
    expected_values = {
        "model_id": spec.model["model_id"],
        "model_revision": spec.model["model_revision"],
        "max_length": spec.data["max_length"],
    }
    for field, expected in expected_values.items():
        if construction.get(field) != expected:
            raise ValueError(f"Manifest/config mismatch at {field}: {manifest_path}")
    dataset_relative = _safe_relative_path(
        output.get("path"),
        "manifest.output.path",
        ("data", "processed"),
    )
    dataset_path = project_root / dataset_relative
    if not dataset_path.is_file():
        raise FileNotFoundError(f"SFT dataset does not exist: {dataset_path}")
    expected_hash = output.get("sha256")
    if not isinstance(expected_hash, str) or _sha256_file(dataset_path) != expected_hash:
        raise RuntimeError(f"SFT dataset SHA256 mismatch: {dataset_path}")
    trajectory_count = _positive_int(output.get("trajectory_count"), "trajectory_count")
    example_count = _positive_int(output.get("decision_example_count"), "decision_example_count")
    return VerifiedDataset(
        split=expected_split,
        manifest_path=manifest_path,
        manifest_sha256=_sha256_file(manifest_path),
        dataset_path=dataset_path,
        dataset_sha256=expected_hash,
        trajectory_count=trajectory_count,
        decision_example_count=example_count,
    )


class ModelFeatureDataset(Dataset[dict[str, list[int]]]):
    """让Transformers Trainer按索引读取已验证的可变长Token样本。"""

    def __init__(self, rows: Sequence[Mapping[str, Sequence[int]]]) -> None:
        if not rows:
            raise ValueError("rows must not be empty.")
        self._rows = tuple(
            {
                name: tuple(int(value) for value in row[name])
                for name in ("input_ids", "attention_mask", "labels")
            }
            for row in rows
        )

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return {name: list(values) for name, values in self._rows[index].items()}


def _load_tokenized_dataset(
    verified: VerifiedDataset,
    tokenizer: object,
    max_length: int,
) -> ModelFeatureDataset:
    examples = tuple(
        iter_tokenized_sft_dataset(
            verified.dataset_path,
            tokenizer,  # type: ignore[arg-type]
            expected_split=verified.split,
            max_length=max_length,
        )
    )
    if len(examples) != verified.decision_example_count:
        raise RuntimeError(
            f"{verified.split.value} Decision Example count does not match Manifest."
        )
    return ModelFeatureDataset(tuple(item.to_model_features() for item in examples))


def _build_lora_model(spec: SFTTrainSpec) -> torch.nn.Module:
    """加载固定基础模型，只开放配置声明的LoRA低秩参数。"""
    model = AutoModelForCausalLM.from_pretrained(
        str(spec.model["model_id"]),
        revision=str(spec.model["model_revision"]),
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation=str(spec.model["attention_implementation"]),
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    return get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=int(spec.lora["rank"]),
            lora_alpha=int(spec.lora["alpha"]),
            lora_dropout=float(spec.lora["dropout"]),
            bias=str(spec.lora["bias"]),
            target_modules=list(spec.lora["target_modules"]),
        ),
    )


def _write_json(path: Path, value: object) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _collect_file_metadata(root: Path) -> dict[str, dict[str, object]]:
    """记录结果文件哈希；Summary不哈希自身，避免自引用悖论。"""
    return {
        path.relative_to(root).as_posix(): {
            "size_bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "summary.json"
    }


def _fixed_subset_loss(
    model: torch.nn.Module,
    dataset: ModelFeatureDataset,
    collator: SFTDataCollator,
    count: int,
    device: torch.device,
) -> float:
    batches = [
        {name: tensor.to(device) for name, tensor in collator([dataset[index]]).items()}
        for index in range(count)
    ]
    return evaluate_mean_loss(model, batches)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--source-git-commit", default="")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="只检查配置、数据哈希和Tokenizer，不加载模型或使用GPU。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = PROJECT_ROOT.resolve()
    os.chdir(project_root)
    spec = load_train_spec(args.config)
    train_verified = _verify_dataset_manifest(
        project_root,
        spec.data["train_manifest_path"],
        SFTSplit.TRAIN,
        spec,
    )
    validation_verified = _verify_dataset_manifest(
        project_root,
        spec.data["validation_manifest_path"],
        SFTSplit.VALIDATION,
        spec,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        str(spec.model["model_id"]),
        revision=str(spec.model["model_revision"]),
        local_files_only=True,
    )
    if tokenizer.padding_side != "right" or not isinstance(tokenizer.pad_token_id, int):
        raise RuntimeError("SFT v1 requires a right-padding tokenizer with pad_token_id.")
    train_dataset = _load_tokenized_dataset(
        train_verified,
        tokenizer,
        int(spec.data["max_length"]),
    )
    validation_dataset = _load_tokenized_dataset(
        validation_verified,
        tokenizer,
        int(spec.data["max_length"]),
    )
    print(f"run_name={spec.payload['run_name']}")
    print(f"train_trajectory_count={train_verified.trajectory_count}")
    print(f"train_decision_example_count={len(train_dataset)}")
    print(f"validation_trajectory_count={validation_verified.trajectory_count}")
    print(f"validation_decision_example_count={len(validation_dataset)}")
    if args.validate_only:
        print("model_loaded=False")
        print("gpu_used=False")
        print("output_written=False")
        print("sft_lora_train_preflight=PASS")
        return

    source_commit = _normalize_commit(args.source_git_commit)
    expected_world_size = int(spec.training["expected_world_size"])
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size != expected_world_size:
        raise RuntimeError(
            f"Expected {expected_world_size} distributed processes, got {world_size}."
        )
    if not torch.cuda.is_available() or torch.cuda.device_count() != world_size:
        raise RuntimeError("Expose exactly one CUDA device per distributed process.")
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    device = torch.device("cuda", local_rank)
    initial_free, total_memory = torch.cuda.mem_get_info(device)
    torch.cuda.reset_peak_memory_stats(device)

    output_dir = project_root / spec.output_dir
    staging_dir = output_dir.parent / f".{output_dir.name}.staging"
    if rank == 0:
        if output_dir.exists():
            raise FileExistsError(f"Refusing to overwrite output: {output_dir}")
        if staging_dir.exists():
            raise FileExistsError(f"Staging output already exists: {staging_dir}")
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        staging_dir.mkdir()
        _write_json(staging_dir / "resolved_config.json", spec.payload)
    dist.barrier()

    seed = int(spec.training["seed"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = _build_lora_model(spec)
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_count = sum(p.numel() for p in model.parameters())
    collator = SFTDataCollator(pad_token_id=tokenizer.pad_token_id)
    trainer_args = TrainingArguments(
        output_dir=str(staging_dir / "trainer"),
        run_name=str(spec.payload["run_name"]),
        num_train_epochs=float(spec.training["num_train_epochs"]),
        per_device_train_batch_size=int(spec.training["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(spec.training["per_device_eval_batch_size"]),
        gradient_accumulation_steps=int(spec.training["gradient_accumulation_steps"]),
        learning_rate=float(spec.training["learning_rate"]),
        weight_decay=float(spec.training["weight_decay"]),
        warmup_ratio=float(spec.training["warmup_ratio"]),
        lr_scheduler_type=str(spec.training["lr_scheduler_type"]),
        max_grad_norm=float(spec.training["max_grad_norm"]),
        bf16=True,
        bf16_full_eval=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="epoch",
        eval_on_start=True,
        save_strategy="no",
        logging_strategy="steps",
        logging_steps=int(spec.training["logging_steps"]),
        logging_first_step=True,
        report_to="none",
        prediction_loss_only=True,
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        seed=seed,
        data_seed=seed,
        local_rank=local_rank,
        log_on_each_node=False,
    )
    trainer = Trainer(
        model=model,
        args=trainer_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=collator,
        processing_class=tokenizer,
    )
    start_time = time.time()
    train_result = trainer.train()
    elapsed_seconds = time.time() - start_time
    eval_rows = [
        row for row in trainer.state.log_history
        if "eval_loss" in row
    ]
    log_history = list(trainer.state.log_history)
    if len(eval_rows) < 2:
        raise RuntimeError("Trainer did not record both initial and final evaluation loss.")
    initial_validation_loss = float(eval_rows[0]["eval_loss"])
    final_validation_loss = float(eval_rows[-1]["eval_loss"])

    reload_count = min(
        int(spec.training["reload_check_example_count"]),
        len(validation_dataset),
    )
    reference_reload_loss = 0.0
    if rank == 0:
        reference_reload_loss = _fixed_subset_loss(
            trainer.model,
            validation_dataset,
            collator,
            reload_count,
            device,
        )
    adapter_dir = staging_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    if rank == 0:
        tokenizer.save_pretrained(adapter_dir)
        trainer.save_state()
    runtime_row = {
        "rank": rank,
        "local_rank": local_rank,
        "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "<not-set>").split(",")[local_rank],
        "gpu_name": torch.cuda.get_device_name(device),
        "initial_free_memory_gib": initial_free / 1024**3,
        "total_memory_gib": total_memory / 1024**3,
        "peak_allocated_memory_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
        "peak_reserved_memory_gib": torch.cuda.max_memory_reserved(device) / 1024**3,
    }
    gathered_runtime: list[dict[str, object] | None] = [None] * world_size
    dist.all_gather_object(gathered_runtime, runtime_row)
    dist.barrier()

    # 释放训练模型后，主进程从磁盘重新加载Adapter并复算固定Validation子集。
    del trainer
    del model
    gc.collect()
    torch.cuda.empty_cache()
    dist.barrier()
    if rank == 0:
        reloaded_base = AutoModelForCausalLM.from_pretrained(
            str(spec.model["model_id"]),
            revision=str(spec.model["model_revision"]),
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation=str(spec.model["attention_implementation"]),
        ).to(device)
        reloaded_model = PeftModel.from_pretrained(
            reloaded_base,
            adapter_dir,
            is_trainable=False,
        )
        reloaded_loss = _fixed_subset_loss(
            reloaded_model,
            validation_dataset,
            collator,
            reload_count,
            device,
        )
        reload_error = abs(reference_reload_loss - reloaded_loss)
        if reload_error > 1e-6:
            raise RuntimeError(f"Reloaded Adapter loss mismatch: {reload_error}")
        summary = {
            "schema_version": 1,
            "run_name": spec.payload["run_name"],
            "purpose": "formal_lora_sft_v1",
            "source_git_commit": source_commit,
            "config": {
                "path": spec.path.as_posix(),
                "sha256": _sha256_file(spec.path),
            },
            "data": {
                "train": {
                    "manifest_path": train_verified.manifest_path.relative_to(project_root).as_posix(),
                    "manifest_sha256": train_verified.manifest_sha256,
                    "dataset_path": train_verified.dataset_path.relative_to(project_root).as_posix(),
                    "dataset_sha256": train_verified.dataset_sha256,
                    "trajectory_count": train_verified.trajectory_count,
                    "decision_example_count": train_verified.decision_example_count,
                },
                "validation": {
                    "manifest_path": validation_verified.manifest_path.relative_to(project_root).as_posix(),
                    "manifest_sha256": validation_verified.manifest_sha256,
                    "dataset_path": validation_verified.dataset_path.relative_to(project_root).as_posix(),
                    "dataset_sha256": validation_verified.dataset_sha256,
                    "trajectory_count": validation_verified.trajectory_count,
                    "decision_example_count": validation_verified.decision_example_count,
                },
            },
            "model": {
                "model_id": spec.model["model_id"],
                "model_revision": spec.model["model_revision"],
                "total_parameter_count": total_count,
                "trainable_parameter_count": trainable_count,
                "trainable_parameter_ratio": trainable_count / total_count,
            },
            "training": {
                **spec.training,
                "world_size": world_size,
                "global_effective_batch_size": (
                    world_size
                    * int(spec.training["per_device_train_batch_size"])
                    * int(spec.training["gradient_accumulation_steps"])
                ),
                "trainer_metrics": train_result.metrics,
                "elapsed_seconds": elapsed_seconds,
                "log_history": log_history,
            },
            "result": {
                "initial_validation_loss": initial_validation_loss,
                "final_validation_loss": final_validation_loss,
                "absolute_validation_loss_reduction": initial_validation_loss - final_validation_loss,
                "relative_validation_loss_reduction": (
                    initial_validation_loss - final_validation_loss
                ) / initial_validation_loss,
                "reload_check_example_count": reload_count,
                "reference_reload_subset_loss": reference_reload_loss,
                "reloaded_subset_loss": reloaded_loss,
                "reload_absolute_error": reload_error,
                "adapter_reload_match": True,
                "checkpoint_kind": "lora_adapter_only",
            },
            "runtime": gathered_runtime,
        }
        _write_json(staging_dir / "summary.json", summary)
        summary["files"] = _collect_file_metadata(staging_dir)
        _write_json(staging_dir / "summary.json", summary)
        os.replace(staging_dir, output_dir)
        print(f"initial_validation_loss={initial_validation_loss:.8f}")
        print(f"final_validation_loss={final_validation_loss:.8f}")
        print(f"reload_absolute_error={reload_error:.10f}")
        print(f"elapsed_seconds={elapsed_seconds:.3f}")
        print(f"summary_path={output_dir / 'summary.json'}")
        print("sft_lora_training=PASS")
        print("adapter_reload=PASS")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
