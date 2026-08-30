"""M5自由生成验收：相同Validation问题与环境，仅切换ReAct/SFT权重。

与SFT Loss评价不同，所有Action都由模型自行生成；Gold只在整批生成后评分。
每题立即落盘，summary.json最后才写入，缺少Summary的目录表示未完成实验。
"""

import argparse
from collections import Counter
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import subprocess
import time
import zipfile

import pyarrow.parquet as pq
import torch
from transformers import set_seed

from budgetrag.agents.qwen import QwenGenerator, DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION
from budgetrag.baselines.react import ReActConfig, REACT_PROMPT_VERSION, run_react
from budgetrag.baselines.react_batch import (
    ReActGenerationInput, ReActBatchGeneration, evaluate_react_batch,
)
from budgetrag.baselines.react_jsonl import react_result_from_payload
from budgetrag.datasets.splits import create_split_ids
from budgetrag.environment.loop import StepOutcome
from budgetrag.retrieval.corpus import build_sample_documents

if __package__:
    from scripts import preflight_heuristic_sft_train as data
    from scripts import run_react_debug_baseline as react
else:
    import preflight_heuristic_sft_train as data
    import run_react_debug_baseline as react


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs/evaluation/sft_validation_v1.json"


def validate_config(config):
    """限定当前阶段数据和模型；严禁通过CLI误接Test或采样解码。"""
    expected = {
        "schema_version", "split", "selection", "sample_count", "seed", "top_k",
        "max_search_calls", "max_steps", "max_new_tokens", "model_id",
        "model_revision", "prompt_version", "training_output", "output_root",
    }
    if not isinstance(config, dict) or set(config) != expected:
        raise ValueError("Unexpected evaluation config fields.")
    for key, value in {
        "schema_version": 1, "split": "validation", "selection": "first_n",
        "model_id": DEFAULT_MODEL_ID, "model_revision": DEFAULT_MODEL_REVISION,
        "prompt_version": REACT_PROMPT_VERSION,
    }.items():
        if type(config[key]) is not type(value) or config[key] != value:
            raise ValueError(f"Unsupported config.{key}.")
    for key in ("sample_count", "seed", "top_k", "max_search_calls", "max_steps", "max_new_tokens"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"config.{key} must be a positive integer.")
    ReActConfig(**{key: config[key] for key in (
        "top_k", "max_search_calls", "max_steps", "max_new_tokens",
        "model_id", "model_revision", "prompt_version",
    )})
    return config


def prepare_inputs(root, sample_count):
    """从官方Train重建内部Validation；仅读取ID/Question/Context三列。

    不复用启发式Builder的accepted子集，避免只测试容易构造示范的题。
    这里不打开官方Validation（项目Test），也不读取答案或Supporting Facts。
    """
    raw = data._load_json_object(root / data.RAW_MANIFEST_PATH)
    split = data._load_json_object(root / data.SPLIT_MANIFEST_PATH)
    if split["source_manifest"] != data.RAW_MANIFEST_PATH.as_posix():
        raise ValueError("Split source Manifest path mismatch.")
    if split["source_manifest_sha256"] != data._file_sha256(root / data.RAW_MANIFEST_PATH):
        raise ValueError("Split source Manifest hash mismatch.")
    paths = data._resolve_verified_split_files(root, raw, "train")
    algorithm = split["algorithm"]
    ids = create_split_ids(data._read_ids(paths), [], **{
        key: algorithm[key] for key in ("namespace", "debug_size", "validation_size")
    })
    for name in ("debug", "train", "validation"):
        expected = split["splits"][name]
        if len(ids[name]) != expected["num_rows"] or data._hash_id_list(ids[name]) != expected["ids_sha256"]:
            raise ValueError(f"Reconstructed {name} split mismatch.")
    if not 0 < sample_count <= len(ids["validation"]):
        raise ValueError("sample_count exceeds Internal Validation size.")
    selected = ids["validation"][:sample_count]
    requested = set(selected)
    items = {}
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(columns=["id", "question", "context"]):
            for row in batch.to_pylist():
                if row["id"] not in requested:
                    continue
                if row["id"] in items:
                    raise ValueError("Duplicate input ID.")
                context = row["context"]
                items[row["id"]] = ReActGenerationInput(
                    row["id"], row["question"],
                    tuple(build_sample_documents(context["title"], context["sentences"])),
                )
    if set(items) != requested:
        raise ValueError("Missing selected Validation input.")
    return tuple(items[sample_id] for sample_id in selected), paths


def verify_adapter(root, config):
    """用训练Summary校验Adapter内容，防止误评估过拟合Smoke权重。"""
    training = data._resolve_project_path(root, config["training_output"])
    summary = data._load_json_object(training / "summary.json")
    if summary["purpose"] != "formal_lora_sft_v1" or summary["result"]["adapter_reload_match"] is not True:
        raise ValueError("Formal SFT Adapter has not passed reload validation.")
    for name in ("adapter/adapter_model.safetensors", "adapter/adapter_config.json"):
        if data._file_sha256(training / name) != summary["files"][name]["sha256"]:
            raise ValueError(f"Adapter hash mismatch: {name}")
    resolved = data._load_json_object(training / "resolved_config.json")
    # 训练主模型由独立保存的配置核对，不能仅依赖Adapter中可为空的revision。
    model = resolved.get("model", resolved)
    if model.get("model_id") != config["model_id"] or model.get("model_revision") != config["model_revision"]:
        raise ValueError("Training/evaluation base model mismatch.")
    return training / "adapter", {
        "path": config["training_output"] + "/adapter",
        "sha256": summary["files"]["adapter/adapter_model.safetensors"]["sha256"],
        "training_summary_sha256": data._file_sha256(training / "summary.json"),
    }


def behavior_statistics(results):
    """分开统计语法合法、环境合法和整题完成，避免混用三个分母。

    JSON能解析但引用不存在的Evidence，属于语法合法、环境非法；某题前两步
    合法而第三步失败，会得到2/3动作合法率，但整题完成率为0。
    """
    steps = [step for result in results for step in result.loop.trajectory.steps]
    generations = [item for result in results for item in result.loop.generations]
    valid = sum(step.outcome in {StepOutcome.SEARCHED, StepOutcome.ANSWERED} for step in steps)
    calls = Counter(result.search_call_count for result in results)
    return {
        "total_actions": len(steps),
        "schema_valid_actions": sum(step.action is not None for step in steps),
        "schema_valid_action_rate": sum(step.action is not None for step in steps) / len(steps),
        "environment_valid_actions": valid,
        "environment_valid_action_rate": valid / len(steps),
        "completed_episodes": sum(result.is_valid_prediction for result in results),
        "episode_completion_rate": sum(result.is_valid_prediction for result in results) / len(results),
        "termination_counts": dict(Counter(result.failure_code or "answered" for result in results)),
        "search_call_distribution": dict(sorted(calls.items())),
        "generation_limit_hits": sum(
            item.generated_token_count == result.config.max_new_tokens
            for result in results for item in result.loop.generations
        ),
        "max_input_tokens": max(item.input_token_count for item in generations),
        "inputs_over_training_4k": sum(item.input_token_count > 4096 for item in generations),
    }


def _write_json(path, payload):
    """新文件独占创建；中断产物保留用于排错，不覆盖任何旧实验。"""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def run_evaluation(config_path=DEFAULT_CONFIG, *, policy, sample_count=None,
                   root=PROJECT_ROOT, generator_factory=None, source_commit=None,
                   validate_only=False, shard_index=0, shard_count=1):
    """先预检，再生成、严格回读、后接Gold评分；同一入口保证对照口径相同。"""
    root = root.resolve()
    config = validate_config(data._load_json_object(config_path))
    if policy not in {"react", "sft"}:
        raise ValueError("policy must be react or sft.")
    if sample_count is not None:
        if type(sample_count) is not int or not 0 < sample_count <= config["sample_count"]:
            raise ValueError("sample_count override must be within configured prefix.")
        config["sample_count"] = sample_count
    if type(shard_count) is not int or shard_count < 1 or type(shard_index) is not int or not 0 <= shard_index < shard_count:
        raise ValueError("Invalid shard index/count.")
    suffix = f"_shard{shard_index}of{shard_count}" if shard_count > 1 else ""
    destination = data._resolve_project_path(root, config["output_root"]) / f'{policy}_first{config["sample_count"]}{suffix}'
    if not destination.is_relative_to((root / "outputs").resolve()):
        raise ValueError("Output must stay within outputs/.")
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite: {destination}")
    inputs, train_paths = prepare_inputs(root, config["sample_count"])
    # 先固定全体问题再按位置分片；每题独立且贪心解码，合并时恢复原顺序。
    inputs = inputs[shard_index::shard_count]
    if not inputs:
        raise ValueError("Empty evaluation shard.")
    adapter_path, adapter = verify_adapter(root, config) if policy == "sft" else (None, None)
    if validate_only:
        print(f"preflight=PASS; policy={policy}; count={len(inputs)}; first_id={inputs[0].sample_id}")
        return {"sample_ids": [item.sample_id for item in inputs], "adapter": adapter}
    baseline_config = ReActConfig(**{key: config[key] for key in (
        "top_k", "max_search_calls", "max_steps", "max_new_tokens",
        "model_id", "model_revision", "prompt_version",
    )})
    runtime = {}
    if generator_factory is None:
        # 工厂注入只供CPU测试。真实运行必须先明确物理/逻辑设备和安全余量。
        physical = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not physical.isdigit() or torch.cuda.device_count() != 1:
            raise RuntimeError("Expose exactly one physical GPU with CUDA_VISIBLE_DEVICES.")
        snapshot = subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu", "--format=csv,noheader,nounits"
        ], text=True)
        selected = next(line for line in snapshot.splitlines() if line.split(",")[0].strip() == physical)
        free_mib = int(selected.split(",")[1])
        if free_mib < 12288:
            raise RuntimeError("Less than 12 GiB free; choose another GPU.")
        runtime = {"gpu_snapshot": snapshot, "physical_gpu": physical,
                   "logical_gpu": "cuda:0", "gpu_count": 1, "initial_free_mib": free_mib,
                   "precision": "bf16_autocast_with_fp32_lora", "parallelism": "single_gpu_inference"}
        torch.cuda.reset_peak_memory_stats()
        generator_factory = QwenGenerator.from_pretrained
    set_seed(config["seed"])
    generator = generator_factory(model_id=config["model_id"], model_revision=config["model_revision"], adapter_path=adapter_path)
    destination.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    source_paths = sorted(set(root.glob("src/**/*.py")) | set(root.glob("scripts/*.py")) | {root / "pyproject.toml"})
    hashes = {path.relative_to(root).as_posix(): data._file_sha256(path) for path in source_paths}
    with zipfile.ZipFile(destination / "source_snapshot.zip", "x", zipfile.ZIP_DEFLATED) as archive:
        for path in source_paths:
            archive.write(path, path.relative_to(root).as_posix())
    provenance = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "source_git_commit": source_commit,
        "server_git": react._data_support._git_state(root),
        "runtime": runtime, "adapter": adapter, "code_sha256": hashes,
        "raw_manifest_sha256": data._file_sha256(root / data.RAW_MANIFEST_PATH),
        "split_manifest_sha256": data._file_sha256(root / data.SPLIT_MANIFEST_PATH),
        "config_sha256": data._file_sha256(config_path),
        "shard": {"index": shard_index, "count": shard_count},
        "gold_loaded_only_after_generation": True,
    }
    _write_json(destination / "resolved_config.json", {**config, "policy": policy, "do_sample": False})
    _write_json(destination / "provenance.json", provenance)
    results = []
    predictions = destination / "predictions.jsonl"
    with predictions.open("x", encoding="utf-8") as stream:
        for index, item in enumerate(inputs, 1):
            result = run_react(item.sample_id, item.question, item.documents, generator, config=baseline_config)
            # 内层保留既有ReAct Loop序列化协议；外层明确权重类型与哈希，防止冒名。
            payload = {"schema_version": 1, "policy": policy, "adapter": adapter, "result": result.to_payload()}
            if react_result_from_payload(payload["result"]) != result:
                raise RuntimeError("Prediction round-trip mismatch.")
            stream.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            results.append(result)
            print(f"progress={index}/{len(inputs)}; id={item.sample_id}; calls={result.search_call_count}; failure={result.failure_code}", flush=True)
    with predictions.open(encoding="utf-8") as stream:
        restored = tuple(react_result_from_payload(json.loads(line)["result"]) for line in stream)
    if restored != tuple(results):
        raise RuntimeError("Disk prediction reload mismatch.")
    gold = react._load_gold_after_generation([item.sample_id for item in inputs], train_paths)
    evaluation = evaluate_react_batch(ReActBatchGeneration(restored, baseline_config), inputs, gold)
    metrics = react._metrics_records(evaluation)
    for row in metrics:
        row["method"] = f"{policy}_agent"
    react._atomic_write_jsonl(destination / "metrics.jsonl", metrics)
    summary = evaluation.to_summary_payload()
    summary.update({"method": f"{policy}_agent", "status": "internal_validation_diagnostic",
                    "experiment_config": config, "adapter": adapter, "provenance": provenance,
                    "action_acceptance": behavior_statistics(restored), "elapsed_seconds": time.monotonic() - started,
                    "limitations": ["Not final Test results; Validation prefix used for M5 acceptance.",
                                    "No JSON repair or gold teacher forcing; failures retained.",
                                    "Dirty source is archived with SHA256; not a clean release commit."]})
    if runtime:
        summary["provenance"]["runtime"].update(
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        )
    summary["files"] = {path.name: {"size_bytes": path.stat().st_size, "sha256": data._file_sha256(path)}
                        for path in sorted(destination.iterdir()) if path.is_file()}
    _write_json(destination / "summary.json", summary)
    print(json.dumps({"evaluation": "PASS", "policy": policy, "statistics": summary["statistics"],
                      "action_acceptance": summary["action_acceptance"]}, ensure_ascii=False), flush=True)
    return summary


def merge_shards(config_path, *, policy, shard_count, sample_count=None, root=PROJECT_ROOT):
    """只读恢复所有分片并验证无重无漏，再按完整前缀顺序重新评分。

    不能平均各分片的动作合法率，因为分片动作数不一定相等；必须先合并原始
    轨迹，再使用总合法动作/总动作计算。任何缺片、哈希或配置错配都拒绝发布。
    """
    if policy not in {"react", "sft"} or type(shard_count) is not int or shard_count < 2:
        raise ValueError("Invalid merge policy/shard count.")
    config = validate_config(data._load_json_object(config_path))
    if sample_count is not None:
        if type(sample_count) is not int or not 0 < sample_count <= config["sample_count"]:
            raise ValueError("Invalid merge sample_count.")
        config["sample_count"] = sample_count
    output = data._resolve_project_path(root, config["output_root"])
    if not output.is_relative_to((root / "outputs").resolve()):
        raise ValueError("Output must stay within outputs/.")
    destination = output / f'{policy}_first{config["sample_count"]}_merged'
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite: {destination}")
    inputs, train_paths = prepare_inputs(root, config["sample_count"])
    results_by_id, shard_sources, reference = {}, [], None
    for index in range(shard_count):
        directory = output / f'{policy}_first{config["sample_count"]}_shard{index}of{shard_count}'
        summary = data._load_json_object(directory / "summary.json")
        provenance = summary["provenance"]
        if summary["method"] != f"{policy}_agent" or summary["experiment_config"] != config:
            raise ValueError("Shard policy/config mismatch.")
        if provenance["shard"] != {"index": index, "count": shard_count}:
            raise ValueError("Shard position mismatch.")
        signature = {key: provenance[key] for key in (
            "source_git_commit", "adapter", "code_sha256", "raw_manifest_sha256", "split_manifest_sha256", "config_sha256"
        )}
        if reference is not None and signature != reference:
            raise ValueError("Shard provenance mismatch.")
        reference = signature
        for name, info in summary["files"].items():
            path = data._resolve_project_path(directory, name)
            if path.stat().st_size != info["size_bytes"] or data._file_sha256(path) != info["sha256"]:
                raise ValueError("Shard file hash mismatch.")
        rows = [json.loads(line) for line in (directory / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        shard_results = []
        for row in rows:
            if set(row) != {"schema_version", "policy", "adapter", "result"} or row["schema_version"] != 1 or row["policy"] != policy or row["adapter"] != reference["adapter"]:
                raise ValueError("Prediction policy/Adapter mismatch.")
            result = react_result_from_payload(row["result"])
            if result.sample_id in results_by_id:
                raise ValueError("Duplicate sample across shards.")
            results_by_id[result.sample_id] = result
            shard_results.append(result)
        if [result.sample_id for result in shard_results] != [item.sample_id for item in inputs[index::shard_count]]:
            raise ValueError("Shard sample selection mismatch.")
        shard_sources.append({"path": str(directory.relative_to(root)),
                              "summary_sha256": data._file_sha256(directory / "summary.json"),
                              "runtime": provenance["runtime"], "elapsed_seconds": summary["elapsed_seconds"]})
    if set(results_by_id) != {item.sample_id for item in inputs}:
        raise ValueError("Merged sample IDs mismatch.")
    results = tuple(results_by_id[item.sample_id] for item in inputs)
    gold = react._load_gold_after_generation([item.sample_id for item in inputs], train_paths)
    evaluation = evaluate_react_batch(ReActBatchGeneration(results, results[0].config), inputs, gold)
    destination.mkdir(parents=True, exist_ok=False)
    react._atomic_write_jsonl(destination / "predictions.jsonl", [
        {"schema_version": 1, "policy": policy, "adapter": reference["adapter"], "result": result.to_payload()}
        for result in results
    ])
    metrics = react._metrics_records(evaluation)
    for row in metrics:
        row["method"] = f"{policy}_agent"
    react._atomic_write_jsonl(destination / "metrics.jsonl", metrics)
    summary = evaluation.to_summary_payload()
    summary.update({"method": f"{policy}_agent", "status": "internal_validation_diagnostic",
                    "experiment_config": config, "adapter": reference["adapter"],
                    "provenance": {**reference, "shards": shard_sources, "gold_loaded_only_after_generation": True},
                    "action_acceptance": behavior_statistics(results),
                    "limitations": ["Internal Validation only; not final Test.",
                                    "Independent GPU inference shards, not DDP or pooled VRAM.",
                                    "Dirty source snapshots archived within each shard."]})
    summary["files"] = {path.name: {"size_bytes": path.stat().st_size, "sha256": data._file_sha256(path)}
                        for path in destination.iterdir() if path.is_file()}
    _write_json(destination / "summary.json", summary)
    print(json.dumps({"merge": "PASS", "policy": policy, "statistics": summary["statistics"],
                      "action_acceptance": summary["action_acceptance"]}), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--policy", choices=("react", "sft"), required=True)
    parser.add_argument("--sample-count", type=int)
    parser.add_argument("--source-git-commit", required=True)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    if args.merge:
        merge_shards(args.config, policy=args.policy, shard_count=args.shard_count, sample_count=args.sample_count)
    else:
        run_evaluation(args.config, policy=args.policy, sample_count=args.sample_count,
                       source_commit=data._normalize_git_commit(args.source_git_commit),
                       validate_only=args.validate_only, shard_index=args.shard_index, shard_count=args.shard_count)
