"""在固定真实小子集上验收多步LoRA训练、日志与Adapter恢复。"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from itertools import islice
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from budgetrag.training.lora_trainer import (
    evaluate_mean_loss,
    run_gradient_accumulation_step,
)
from budgetrag.training.sft_collator import SFTDataCollator
from budgetrag.training.sft_dataset import iter_tokenized_sft_dataset
from budgetrag.training.sft_schema import SFTSplit
from budgetrag.training.sft_tokenization import IGNORE_INDEX


DEFAULT_CONFIG_PATH = Path("configs/training/sft_lora_overfit_v1.json")


def _load_json(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"{path} must contain one JSON object.")
    return payload


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: object) -> None:
    """在事务目录中写入规范JSON并刷盘，最终由目录级发布保证完整性。"""
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            )
        handle.flush()
        os.fsync(handle.fileno())


def _require_positive_int(value: object, location: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{location} must be an integer.")
    if value <= 0:
        raise ValueError(f"{location} must be positive.")
    return value


def _validate_output_path(value: object) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("output_dir must be a non-empty string.")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("output_dir must be a safe repository-relative path.")
    if len(path.parts) < 3 or path.parts[:2] != ("outputs", "training"):
        raise ValueError("output_dir must be inside outputs/training/.")
    return path


def _load_configs(path: Path) -> tuple[dict[str, object], dict[str, object], Path]:
    config = _load_json(path)
    expected_fields = {
        "schema_version",
        "run_name",
        "base_smoke_config_path",
        "training_example_count",
        "optimizer_steps",
        "output_dir",
    }
    if set(config) != expected_fields or config.get("schema_version") != 1:
        raise ValueError("Overfit config fields or schema_version are invalid.")
    if not isinstance(config.get("run_name"), str) or not config["run_name"]:
        raise ValueError("run_name must be a non-empty string.")
    base_path_value = config.get("base_smoke_config_path")
    if not isinstance(base_path_value, str) or not base_path_value:
        raise ValueError("base_smoke_config_path must be a non-empty string.")
    base_path = Path(base_path_value)
    if base_path.is_absolute() or ".." in base_path.parts:
        raise ValueError("base_smoke_config_path must be repository-relative.")
    base = _load_json(base_path)

    example_count = _require_positive_int(
        config.get("training_example_count"),
        "training_example_count",
    )
    optimizer_steps = _require_positive_int(
        config.get("optimizer_steps"),
        "optimizer_steps",
    )
    optimization = base.get("optimization")
    if not isinstance(optimization, dict):
        raise TypeError("base optimization must be an object.")
    accumulation_steps = _require_positive_int(
        optimization.get("gradient_accumulation_steps"),
        "gradient_accumulation_steps",
    )
    if example_count != accumulation_steps:
        raise ValueError(
            "training_example_count must equal gradient_accumulation_steps so "
            "each optimizer update consumes one complete fixed subset."
        )
    if optimizer_steps > 20:
        raise ValueError("The engineering overfit smoke test allows at most 20 steps.")
    return config, base, _validate_output_path(config.get("output_dir"))


def _load_dataset_from_manifest(
    base: dict[str, object],
) -> tuple[Path, str, dict[str, object]]:
    model = base.get("model")
    data = base.get("data")
    if not isinstance(model, dict) or not isinstance(data, dict):
        raise TypeError("base model and data sections must be objects.")
    manifest_path = Path(str(data.get("manifest_path")))
    manifest = _load_json(manifest_path)
    output = manifest.get("output")
    construction = manifest.get("construction")
    if not isinstance(output, dict) or not isinstance(construction, dict):
        raise TypeError("SFT manifest sections are invalid.")
    for field in ("model_id", "model_revision", "max_length"):
        if construction.get(field) != (
            model.get(field) if field != "max_length" else data.get(field)
        ):
            raise ValueError(f"Base config and SFT manifest differ at {field}.")
    dataset_path = Path(str(output.get("path")))
    expected_sha256 = output.get("sha256")
    if not dataset_path.is_file():
        raise FileNotFoundError(f"SFT dataset does not exist: {dataset_path}")
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
        raise ValueError("SFT manifest SHA256 is invalid.")
    actual_sha256 = _sha256_file(dataset_path)
    if actual_sha256 != expected_sha256:
        raise RuntimeError("SFT dataset SHA256 does not match its manifest.")
    return dataset_path, actual_sha256, manifest


def _build_lora_model(
    base: dict[str, object],
    *,
    adapter_path: Path | None = None,
) -> torch.nn.Module:
    model_config = base["model"]
    lora_config = base["lora"]
    if not isinstance(model_config, dict) or not isinstance(lora_config, dict):
        raise TypeError("base model and lora sections must be objects.")
    model = AutoModelForCausalLM.from_pretrained(
        str(model_config["model_id"]),
        revision=str(model_config["model_revision"]),
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation=str(model_config["attention_implementation"]),
    )
    model.config.use_cache = False
    if adapter_path is not None:
        return PeftModel.from_pretrained(
            model,
            adapter_path,
            is_trainable=False,
        )

    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    return get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=int(lora_config["rank"]),
            lora_alpha=int(lora_config["alpha"]),
            lora_dropout=float(lora_config["dropout"]),
            bias=str(lora_config["bias"]),
            target_modules=list(lora_config["target_modules"]),
        ),
    )


def _git_state() -> dict[str, object]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--short"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return {"commit": commit, "dirty": bool(status.strip())}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a fixed-subset multi-step LoRA overfit smoke test."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="检查配置、数据和Tokenizer，不加载模型或创建输出。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config, base, output_dir = _load_configs(args.config)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_dir}")
    dataset_path, dataset_sha256, manifest = _load_dataset_from_manifest(base)
    model_config = base["model"]
    data_config = base["data"]
    optimization = base["optimization"]
    if not all(
        isinstance(section, dict)
        for section in (model_config, data_config, optimization)
    ):
        raise TypeError("base model, data and optimization sections must be objects.")

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_config["model_id"]),
        revision=str(model_config["model_revision"]),
        local_files_only=True,
    )
    if tokenizer.padding_side != "right":
        raise RuntimeError("SFT v1 requires right padding.")
    pad_token_id = tokenizer.pad_token_id
    if isinstance(pad_token_id, bool) or not isinstance(pad_token_id, int):
        raise RuntimeError("Tokenizer must define one integer pad_token_id.")

    example_count = int(config["training_example_count"])
    examples = tuple(
        islice(
            iter_tokenized_sft_dataset(
                dataset_path,
                tokenizer,
                expected_split=SFTSplit.TRAIN,
                max_length=int(data_config["max_length"]),
            ),
            example_count,
        )
    )
    if len(examples) != example_count:
        raise RuntimeError("The SFT dataset does not contain enough examples.")
    collator = SFTDataCollator(pad_token_id=pad_token_id)
    cpu_batches = [
        collator([example.to_model_features()])
        for example in examples
    ]
    example_lengths = [example.total_token_count for example in examples]
    supervised_counts = [
        sum(label != IGNORE_INDEX for label in example.labels)
        for example in examples
    ]

    print(f"run_name={config['run_name']}")
    print(f"config_path={args.config}")
    print(f"output_dir={output_dir}")
    print(f"dataset_path={dataset_path}")
    print(f"dataset_sha256={dataset_sha256}")
    print(f"training_example_count={example_count}")
    print(f"optimizer_steps={config['optimizer_steps']}")
    print(f"gradient_accumulation_steps={optimization['gradient_accumulation_steps']}")
    print(f"example_lengths={example_lengths}")
    print(f"supervised_token_counts={supervised_counts}")
    if args.validate_only:
        print("model_loaded=False")
        print("gpu_used=False")
        print("output_written=False")
        print("lora_overfit_preflight=PASS")
        return

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA GPU for overfit smoke training.")
    seed = int(optimization["seed"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    initial_free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    device_batches = [
        {name: tensor.to("cuda:0") for name, tensor in batch.items()}
        for batch in cpu_batches
    ]

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_path: Path | None = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.",
            dir=output_dir.parent,
        )
    )
    try:
        model = _build_lora_model(base)
        trainable_parameters = [
            parameter for parameter in model.parameters() if parameter.requires_grad
        ]
        if not trainable_parameters:
            raise RuntimeError("LoRA model has no trainable parameters.")
        optimizer = torch.optim.AdamW(
            trainable_parameters,
            lr=float(optimization["learning_rate"]),
            weight_decay=float(optimization["weight_decay"]),
        )

        initial_eval_loss = evaluate_mean_loss(model, device_batches)
        train_log: list[dict[str, object]] = []
        for optimizer_step in range(1, int(config["optimizer_steps"]) + 1):
            metrics = run_gradient_accumulation_step(
                model,
                device_batches,
                optimizer,
                max_grad_norm=float(optimization["max_grad_norm"]),
            )
            row = {
                "optimizer_step": optimizer_step,
                "micro_batch_count": metrics.micro_batch_count,
                "supervised_token_count": metrics.supervised_token_count,
                "mean_train_loss": metrics.mean_loss,
                "gradient_norm_before_clip": metrics.gradient_norm_before_clip,
                "learning_rate": float(optimization["learning_rate"]),
            }
            train_log.append(row)
            print(
                f"optimizer_step={optimizer_step}; "
                f"mean_train_loss={metrics.mean_loss:.8f}; "
                f"gradient_norm={metrics.gradient_norm_before_clip:.8f}"
            )

        trained_eval_loss = evaluate_mean_loss(model, device_batches)
        if not trained_eval_loss < initial_eval_loss:
            raise RuntimeError(
                "Fixed-subset evaluation loss did not decrease after training."
            )

        adapter_path = staging_path / "adapter"
        model.save_pretrained(adapter_path, safe_serialization=True)
        _write_jsonl(staging_path / "train_log.jsonl", train_log)
        _write_json(
            staging_path / "resolved_config.json",
            {"overfit": config, "base_smoke": base},
        )
        adapter_files = {
            str(path.relative_to(staging_path)): {
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
            for path in sorted(adapter_path.rglob("*"))
            if path.is_file()
        }

        del optimizer
        del model
        gc.collect()
        torch.cuda.empty_cache()

        reloaded_model = _build_lora_model(base, adapter_path=adapter_path)
        reloaded_eval_loss = evaluate_mean_loss(reloaded_model, device_batches)
        loss_restore_absolute_error = abs(reloaded_eval_loss - trained_eval_loss)
        if loss_restore_absolute_error > 1e-6:
            raise RuntimeError(
                "Reloaded Adapter loss differs from the pre-save trained loss: "
                f"error={loss_restore_absolute_error}."
            )
        torch.cuda.synchronize()

        summary = {
            "schema_version": 1,
            "run_name": config["run_name"],
            "purpose": "engineering_overfit_smoke",
            "git": _git_state(),
            "config": {
                "path": str(args.config),
                "sha256": _sha256_file(args.config),
                "base_path": str(config["base_smoke_config_path"]),
                "base_sha256": _sha256_file(
                    Path(str(config["base_smoke_config_path"]))
                ),
            },
            "data": {
                "manifest_path": str(data_config["manifest_path"]),
                "manifest_sha256": _sha256_file(
                    Path(str(data_config["manifest_path"]))
                ),
                "dataset_path": str(dataset_path),
                "dataset_sha256": dataset_sha256,
                "example_ids": [example.example_id for example in examples],
                "sample_ids": [example.sample_id for example in examples],
                "step_numbers": [example.step_number for example in examples],
                "sequence_lengths": example_lengths,
                "supervised_token_counts": supervised_counts,
                "manifest_decision_example_count": manifest["output"][
                    "decision_example_count"
                ],
            },
            "training": {
                "optimizer": "AdamW",
                "optimizer_steps": config["optimizer_steps"],
                "micro_batch_size": 1,
                "gradient_accumulation_steps": optimization[
                    "gradient_accumulation_steps"
                ],
                "effective_batch_size": optimization[
                    "gradient_accumulation_steps"
                ],
                "learning_rate": optimization["learning_rate"],
                "max_grad_norm": optimization["max_grad_norm"],
                "seed": optimization["seed"],
                "train_log": train_log,
            },
            "result": {
                "initial_eval_loss": initial_eval_loss,
                "trained_eval_loss": trained_eval_loss,
                "reloaded_eval_loss": reloaded_eval_loss,
                "absolute_loss_reduction": initial_eval_loss - trained_eval_loss,
                "relative_loss_reduction": (
                    initial_eval_loss - trained_eval_loss
                )
                / initial_eval_loss,
                "reload_absolute_error": loss_restore_absolute_error,
                "adapter_reload_match": True,
                "checkpoint_kind": "lora_adapter_only",
            },
            "runtime": {
                "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "<not-set>"),
                "logical_gpu": "cuda:0",
                "gpu_name": torch.cuda.get_device_name(0),
                "initial_free_memory_gib": initial_free_bytes / 1024**3,
                "total_gpu_memory_gib": total_bytes / 1024**3,
                "peak_allocated_memory_gib": (
                    torch.cuda.max_memory_allocated() / 1024**3
                ),
                "peak_reserved_memory_gib": (
                    torch.cuda.max_memory_reserved() / 1024**3
                ),
            },
            "files": adapter_files,
        }
        _write_json(staging_path / "summary.json", summary)
        if output_dir.exists():
            raise FileExistsError(
                f"Output appeared during training; refusing overwrite: {output_dir}"
            )
        os.replace(staging_path, output_dir)
        staging_path = None

        print(f"initial_eval_loss={initial_eval_loss:.8f}")
        print(f"trained_eval_loss={trained_eval_loss:.8f}")
        print(f"reloaded_eval_loss={reloaded_eval_loss:.8f}")
        print(f"reload_absolute_error={loss_restore_absolute_error:.10f}")
        print(f"peak_allocated_memory_gib={summary['runtime']['peak_allocated_memory_gib']:.3f}")
        print(f"peak_reserved_memory_gib={summary['runtime']['peak_reserved_memory_gib']:.3f}")
        print(f"adapter_path={output_dir / 'adapter'}")
        print(f"summary_path={output_dir / 'summary.json'}")
        print("lora_overfit_training=PASS")
        print("adapter_reload=PASS")
    finally:
        if staging_path is not None and staging_path.exists():
            shutil.rmtree(staging_path)


if __name__ == "__main__":
    main()
