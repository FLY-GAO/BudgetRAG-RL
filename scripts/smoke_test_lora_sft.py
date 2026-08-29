"""使用真实SFT样本执行一次Qwen LoRA前向、反向和参数更新。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as functional
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from budgetrag.training.sft_collator import SFTDataCollator
from budgetrag.training.sft_dataset import iter_tokenized_sft_dataset
from budgetrag.training.sft_schema import SFTSplit
from budgetrag.training.sft_tokenization import IGNORE_INDEX


DEFAULT_CONFIG_PATH = Path("configs/training/sft_lora_smoke_v1.json")


def _sha256_file(path: Path) -> str:
    """分块计算文件SHA256，训练前确认数据仍与Manifest一致。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_mapping(value: object, location: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{location} must be an object.")
    return value


def _require_int(value: object, location: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{location} must be an integer.")
    if value < minimum:
        raise ValueError(f"{location} must be at least {minimum}.")
    return value


def _require_float(
    value: object,
    location: str,
    *,
    minimum: float = 0.0,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{location} must be numeric.")
    result = float(value)
    if not math.isfinite(result) or result < minimum:
        raise ValueError(f"{location} must be finite and at least {minimum}.")
    return result


def _load_config(path: Path) -> dict[str, object]:
    """读取并验证Smoke配置中会影响显存或训练行为的关键字段。"""
    with path.open("r", encoding="utf-8") as handle:
        config = _require_mapping(json.load(handle), "config")
    expected_sections = {
        "schema_version",
        "run_name",
        "model",
        "data",
        "lora",
        "optimization",
        "smoke",
    }
    if set(config) != expected_sections:
        raise ValueError("LoRA smoke config has missing or unknown top-level fields.")
    if config["schema_version"] != 1:
        raise ValueError("Unsupported LoRA smoke schema_version.")

    model = _require_mapping(config["model"], "model")
    data = _require_mapping(config["data"], "data")
    lora = _require_mapping(config["lora"], "lora")
    optimization = _require_mapping(config["optimization"], "optimization")
    smoke = _require_mapping(config["smoke"], "smoke")
    for location, value in (
        ("run_name", config["run_name"]),
        ("model.model_id", model.get("model_id")),
        ("model.model_revision", model.get("model_revision")),
        ("data.manifest_path", data.get("manifest_path")),
    ):
        if not isinstance(value, str) or not value:
            raise ValueError(f"{location} must be a non-empty string.")
    if model.get("dtype") != "bfloat16":
        raise ValueError("LoRA smoke currently requires bfloat16.")
    if model.get("attention_implementation") != "sdpa":
        raise ValueError("LoRA smoke currently requires SDPA attention.")
    if model.get("gradient_checkpointing") is not True:
        raise ValueError("LoRA smoke requires gradient checkpointing.")

    max_length = _require_int(data.get("max_length"), "data.max_length")
    stress_length = _require_int(
        data.get("stress_sequence_length"),
        "data.stress_sequence_length",
    )
    if stress_length != max_length:
        raise ValueError("stress_sequence_length must equal data.max_length.")
    if _require_int(data.get("micro_batch_size"), "data.micro_batch_size") != 1:
        raise ValueError("The first 24GB smoke test requires micro_batch_size=1.")

    rank = _require_int(lora.get("rank"), "lora.rank")
    alpha = _require_int(lora.get("alpha"), "lora.alpha")
    if alpha < rank:
        raise ValueError("lora.alpha must be at least lora.rank.")
    dropout = _require_float(lora.get("dropout"), "lora.dropout")
    if dropout >= 1.0:
        raise ValueError("lora.dropout must be smaller than 1.")
    if lora.get("bias") != "none":
        raise ValueError("The first smoke test trains no bias parameters.")
    target_modules = lora.get("target_modules")
    if not isinstance(target_modules, list) or not target_modules:
        raise ValueError("lora.target_modules must be a non-empty list.")
    if any(not isinstance(name, str) or not name for name in target_modules):
        raise TypeError("lora.target_modules must contain non-empty strings.")
    if len(set(target_modules)) != len(target_modules):
        raise ValueError("lora.target_modules must not contain duplicates.")

    _require_float(
        optimization.get("learning_rate"),
        "optimization.learning_rate",
    )
    _require_float(
        optimization.get("weight_decay"),
        "optimization.weight_decay",
    )
    _require_int(
        optimization.get("gradient_accumulation_steps"),
        "optimization.gradient_accumulation_steps",
    )
    _require_float(
        optimization.get("max_grad_norm"),
        "optimization.max_grad_norm",
    )
    _require_int(optimization.get("seed"), "optimization.seed", minimum=0)
    if _require_int(smoke.get("optimizer_steps"), "smoke.optimizer_steps") != 1:
        raise ValueError("The smoke test must perform exactly one optimizer step.")
    if smoke.get("save_checkpoint") is not False:
        raise ValueError("The smoke test must not save a checkpoint.")
    return config


def _load_data_manifest(
    manifest_path: Path,
    *,
    expected_model_id: str,
    expected_model_revision: str,
    expected_max_length: int,
) -> tuple[Path, str]:
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = _require_mapping(json.load(handle), "data manifest")
    output = _require_mapping(manifest.get("output"), "data manifest.output")
    construction = _require_mapping(
        manifest.get("construction"),
        "data manifest.construction",
    )
    if construction.get("model_id") != expected_model_id:
        raise ValueError("Training config and data manifest model_id differ.")
    if construction.get("model_revision") != expected_model_revision:
        raise ValueError("Training config and data manifest model_revision differ.")
    if construction.get("max_length") != expected_max_length:
        raise ValueError("Training config and data manifest max_length differ.")
    dataset_path = Path(str(output.get("path")))
    expected_sha256 = output.get("sha256")
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
        raise ValueError("Data manifest must define one SHA256 digest.")
    if not dataset_path.is_file():
        raise FileNotFoundError(f"SFT dataset does not exist: {dataset_path}")
    actual_sha256 = _sha256_file(dataset_path)
    if actual_sha256 != expected_sha256:
        raise RuntimeError("SFT dataset SHA256 does not match its manifest.")
    return dataset_path, actual_sha256


def _right_pad_batch(
    batch: dict[str, torch.Tensor],
    *,
    target_length: int,
    pad_token_id: int,
) -> dict[str, torch.Tensor]:
    """只为4K显存压力测试继续右补齐，真实监督区域保持不变。"""
    current_length = batch["input_ids"].shape[1]
    if current_length > target_length:
        raise ValueError("Real batch is longer than the configured stress length.")
    padding_length = target_length - current_length
    if padding_length == 0:
        return {name: tensor.clone() for name, tensor in batch.items()}
    return {
        "input_ids": functional.pad(
            batch["input_ids"],
            (0, padding_length),
            value=pad_token_id,
        ),
        "attention_mask": functional.pad(
            batch["attention_mask"],
            (0, padding_length),
            value=0,
        ),
        "labels": functional.pad(
            batch["labels"],
            (0, padding_length),
            value=IGNORE_INDEX,
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one real 4K Qwen LoRA optimizer-step smoke test."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="只检查配置、依赖、数据和Tokenizer，不加载模型或使用GPU。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = _load_config(args.config)
    model_config = _require_mapping(config["model"], "model")
    data_config = _require_mapping(config["data"], "data")
    lora_config = _require_mapping(config["lora"], "lora")
    optimization = _require_mapping(config["optimization"], "optimization")

    model_id = str(model_config["model_id"])
    model_revision = str(model_config["model_revision"])
    max_length = int(data_config["max_length"])
    manifest_path = Path(str(data_config["manifest_path"]))
    dataset_path, dataset_sha256 = _load_data_manifest(
        manifest_path,
        expected_model_id=model_id,
        expected_model_revision=model_revision,
        expected_max_length=max_length,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=model_revision,
        local_files_only=True,
    )
    if tokenizer.padding_side != "right":
        raise RuntimeError("SFT v1 requires a right-padding tokenizer.")
    pad_token_id = tokenizer.pad_token_id
    if isinstance(pad_token_id, bool) or not isinstance(pad_token_id, int):
        raise RuntimeError("Tokenizer must define one integer pad_token_id.")

    # 扫描407项并保留最长真实样本，使4K压力测试接近当前数据的最坏情况。
    longest_example = max(
        iter_tokenized_sft_dataset(
            dataset_path,
            tokenizer,
            expected_split=SFTSplit.TRAIN,
            max_length=max_length,
        ),
        key=lambda example: example.total_token_count,
    )
    collator = SFTDataCollator(pad_token_id=pad_token_id)
    real_batch = collator([longest_example.to_model_features()])
    stress_batch = _right_pad_batch(
        real_batch,
        target_length=int(data_config["stress_sequence_length"]),
        pad_token_id=pad_token_id,
    )
    real_supervised_count = sum(
        label != IGNORE_INDEX for label in longest_example.labels
    )
    stress_supervised_count = int(
        (stress_batch["labels"] != IGNORE_INDEX).sum().item()
    )
    if stress_supervised_count != real_supervised_count:
        raise RuntimeError("4K stress padding changed the supervised token count.")

    print(f"run_name={config['run_name']}")
    print(f"config_path={args.config}")
    print(f"manifest_path={manifest_path}")
    print(f"dataset_path={dataset_path}")
    print(f"dataset_sha256={dataset_sha256}")
    print(f"model_id={model_id}")
    print(f"model_revision={model_revision}")
    print(f"peft_version={__import__('peft').__version__}")
    print(f"tokenizer_class={type(tokenizer).__name__}")
    print(f"padding_side={tokenizer.padding_side}")
    print(f"pad_token_id={pad_token_id}")
    print(f"sample_id={longest_example.sample_id}")
    print(f"step_number={longest_example.step_number}")
    print(f"real_sequence_length={longest_example.total_token_count}")
    print(f"stress_sequence_length={stress_batch['input_ids'].shape[1]}")
    print(f"supervised_token_count={real_supervised_count}")
    print(f"target_modules={lora_config['target_modules']}")
    print(f"lora_rank={lora_config['rank']}")
    print(f"lora_alpha={lora_config['alpha']}")
    print(f"gradient_accumulation_steps={optimization['gradient_accumulation_steps']}")
    if args.validate_only:
        print("model_loaded=False")
        print("gpu_used=False")
        print("lora_sft_preflight=PASS")
        return

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA GPU for the LoRA smoke test.")
    seed = int(optimization["seed"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    initial_free_bytes, total_bytes = torch.cuda.mem_get_info(0)

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=model_revision,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation=str(model_config["attention_implementation"]),
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    model = get_peft_model(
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
    model.train()

    trainable_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    if not trainable_parameters:
        raise RuntimeError("PEFT created no trainable parameters.")
    if any("lora_" not in name for name, _ in trainable_parameters):
        raise RuntimeError("A non-LoRA parameter was unexpectedly trainable.")
    total_parameter_count = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameter_count = sum(
        parameter.numel() for _, parameter in trainable_parameters
    )

    device_batch = {
        name: tensor.to("cuda:0", non_blocking=True)
        for name, tensor in stress_batch.items()
    }
    optimizer = torch.optim.AdamW(
        [parameter for _, parameter in trainable_parameters],
        lr=float(optimization["learning_rate"]),
        weight_decay=float(optimization["weight_decay"]),
    )
    optimizer.zero_grad(set_to_none=True)
    outputs = model(**device_batch, use_cache=False)
    loss = outputs.loss
    if loss is None or not torch.isfinite(loss):
        raise RuntimeError(f"LoRA smoke loss is not finite: {loss}")
    loss.backward()

    parameters_with_gradient = [
        (name, parameter)
        for name, parameter in trainable_parameters
        if parameter.grad is not None and torch.count_nonzero(parameter.grad).item() > 0
    ]
    if not parameters_with_gradient:
        raise RuntimeError("No LoRA parameter received a non-zero gradient.")
    gradient_norm = torch.nn.utils.clip_grad_norm_(
        [parameter for _, parameter in trainable_parameters],
        max_norm=float(optimization["max_grad_norm"]),
    )
    if not torch.isfinite(gradient_norm):
        raise RuntimeError("LoRA gradient norm is not finite.")

    changed_name, changed_parameter = parameters_with_gradient[0]
    parameter_before_step = changed_parameter.detach().clone()
    optimizer.step()
    torch.cuda.synchronize()
    if torch.equal(parameter_before_step, changed_parameter.detach()):
        raise RuntimeError("Optimizer step did not change a LoRA parameter.")

    print(f"physical_gpu={os.environ.get('CUDA_VISIBLE_DEVICES', '<not-set>')}")
    print("logical_gpu=cuda:0")
    print(f"gpu_name={torch.cuda.get_device_name(0)}")
    print(f"initial_free_memory_gib={initial_free_bytes / 1024**3:.3f}")
    print(f"total_gpu_memory_gib={total_bytes / 1024**3:.3f}")
    print(f"total_parameter_count={total_parameter_count}")
    print(f"trainable_parameter_count={trainable_parameter_count}")
    print(
        "trainable_parameter_ratio="
        f"{trainable_parameter_count / total_parameter_count:.8f}"
    )
    print(f"parameters_with_nonzero_gradient={len(parameters_with_gradient)}")
    print(f"loss={loss.detach().float().item():.8f}")
    print(f"gradient_norm_before_clip={gradient_norm.detach().float().item():.8f}")
    print(f"updated_parameter={changed_name}")
    print(f"peak_allocated_memory_gib={torch.cuda.max_memory_allocated() / 1024**3:.3f}")
    print(f"peak_reserved_memory_gib={torch.cuda.max_memory_reserved() / 1024**3:.3f}")
    print("optimizer_step_count=1")
    print("checkpoint_saved=False")
    print("lora_sft_smoke_test=PASS")


if __name__ == "__main__":
    main()
