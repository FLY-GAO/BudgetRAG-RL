"""Canonical SFT轨迹的原子JSONL写入与严格流式读取。"""

import json
import os
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import NoReturn

from budgetrag.training.sft_schema import (
    CanonicalSFTTrajectory,
    SFTSplit,
    canonical_sft_trajectory_from_payload,
)


class SFTTrajectoryJsonlError(ValueError):
    """表示JSONL某一行不能作为可信SFT训练轨迹使用。"""

    def __init__(self, path: Path, line_number: int, message: str) -> None:
        self.path = path
        self.line_number = line_number
        super().__init__(f"{path}: line {line_number}: {message}")


class _DuplicateJsonKeyError(ValueError):
    """区分重复JSON字段和普通JSON语法错误。"""


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """拒绝``json.loads``默认会静默覆盖的重复字段。"""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateJsonKeyError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _reject_non_standard_constant(value: str) -> NoReturn:
    """拒绝NaN和Infinity等不属于标准JSON的Python扩展值。"""
    raise ValueError(f"non-standard JSON constant: {value}")


def _register_batch_member(
    trajectory: CanonicalSFTTrajectory,
    *,
    file_split: SFTSplit | None,
    seen_trajectory_ids: set[str],
    seen_sample_ids: set[str],
) -> SFTSplit:
    """校验单文件Split与唯一性，并返回该文件固定的Split。

    一个样本只允许贡献一条Canonical轨迹。否则同一道题可能因为重复写入或
    不同构造版本而被训练多次，悄悄改变数据权重。
    """
    current_split = trajectory.source.split
    if file_split is not None and current_split != file_split:
        raise ValueError(
            "mixed SFT splits are not allowed; "
            f"expected {file_split.value}, got {current_split.value}."
        )
    if trajectory.trajectory_id in seen_trajectory_ids:
        raise ValueError(
            f"duplicate trajectory_id: {trajectory.trajectory_id}."
        )
    if trajectory.source.sample_id in seen_sample_ids:
        raise ValueError(
            f"duplicate sample_id: {trajectory.source.sample_id}."
        )

    seen_trajectory_ids.add(trajectory.trajectory_id)
    seen_sample_ids.add(trajectory.source.sample_id)
    return current_split if file_split is None else file_split


def write_sft_trajectories_jsonl(
    path: str | Path,
    trajectories: Iterable[CanonicalSFTTrajectory],
) -> int:
    """原子写入同一Split的Canonical SFT轨迹并返回条数。

    所有对象先写入目标目录中的临时文件，完成序列化、唯一性检查和
    ``fsync``后才用``os.replace``发布。任何中途错误都保留旧目标文件，
    并清理不完整的临时文件。为避免误覆盖成空训练集，空输入会被拒绝。
    """
    destination = Path(path)
    if not destination.parent.is_dir():
        raise FileNotFoundError(
            f"SFT output directory does not exist: {destination.parent}"
        )
    if not isinstance(trajectories, Iterable):
        raise TypeError(
            "trajectories must be an iterable of CanonicalSFTTrajectory objects."
        )

    temporary_path: Path | None = None
    count = 0
    file_split: SFTSplit | None = None
    seen_trajectory_ids: set[str] = set()
    seen_sample_ids: set[str] = set()
    try:
        # 临时文件必须与目标同目录，保证replace不跨文件系统并具有原子性。
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            for index, trajectory in enumerate(trajectories):
                if not isinstance(trajectory, CanonicalSFTTrajectory):
                    raise TypeError(
                        "trajectories["
                        f"{index}] must be a CanonicalSFTTrajectory."
                    )
                try:
                    file_split = _register_batch_member(
                        trajectory,
                        file_split=file_split,
                        seen_trajectory_ids=seen_trajectory_ids,
                        seen_sample_ids=seen_sample_ids,
                    )
                except ValueError as error:
                    raise ValueError(f"trajectories[{index}]: {error}") from error
                stream.write(trajectory.to_json())
                stream.write("\n")
                count += 1

            if count == 0:
                raise ValueError(
                    "trajectories must contain at least one "
                    "CanonicalSFTTrajectory."
                )
            stream.flush()
            os.fsync(stream.fileno())

        os.replace(temporary_path, destination)
        temporary_path = None
        return count
    finally:
        # 正常发布后临时路径已经不存在；异常时删除未完成文件。
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def iter_sft_trajectories_jsonl(
    path: str | Path,
    *,
    expected_split: SFTSplit | None = None,
) -> Iterator[CanonicalSFTTrajectory]:
    """逐行严格恢复Canonical SFT轨迹并检查Split与唯一性。

    使用Iterator可避免一次把数万条轨迹放进内存；只保留ID集合用于检测
    重复。``expected_split``可让训练入口明确要求Train或Validation文件，
    防止路径配置错误后读取了另一个划分。
    """
    if expected_split is not None and not isinstance(expected_split, SFTSplit):
        raise TypeError("expected_split must be an SFTSplit or None.")

    source = Path(path)
    file_split = expected_split
    seen_trajectory_ids: set[str] = set()
    seen_sample_ids: set[str] = set()
    with source.open("r", encoding="utf-8", newline="") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            if not raw_line.strip():
                raise SFTTrajectoryJsonlError(source, line_number, "blank line")
            try:
                payload = json.loads(
                    raw_line,
                    object_pairs_hook=_unique_json_object,
                    parse_constant=_reject_non_standard_constant,
                )
            except ValueError as error:
                raise SFTTrajectoryJsonlError(
                    source,
                    line_number,
                    f"invalid JSON: {error}",
                ) from error

            try:
                trajectory = canonical_sft_trajectory_from_payload(payload)
                file_split = _register_batch_member(
                    trajectory,
                    file_split=file_split,
                    seen_trajectory_ids=seen_trajectory_ids,
                    seen_sample_ids=seen_sample_ids,
                )
            except (TypeError, ValueError) as error:
                raise SFTTrajectoryJsonlError(
                    source,
                    line_number,
                    f"invalid SFT trajectory payload: {error}",
                ) from error
            yield trajectory
