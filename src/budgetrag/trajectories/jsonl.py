"""Trajectory JSONL的原子写入与严格逐行读取。"""

import json
import os
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import NoReturn

from budgetrag.trajectories.schema import Trajectory
from budgetrag.trajectories.serialization import trajectory_from_payload


class TrajectoryJsonlError(ValueError):
    """表示JSONL中某一行无法恢复为可信Trajectory。"""

    def __init__(self, path: Path, line_number: int, message: str) -> None:
        self.path = path
        self.line_number = line_number
        super().__init__(f"{path}: line {line_number}: {message}")


class _DuplicateJsonKeyError(ValueError):
    """区分JSON重复字段和普通语法错误。"""


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """拒绝标准json.loads默认会静默覆盖的重复字段。"""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateJsonKeyError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _reject_non_standard_constant(value: str) -> NoReturn:
    """拒绝NaN和Infinity等不属于标准JSON的Python扩展值。"""
    raise ValueError(f"non-standard JSON constant: {value}")


def write_trajectories_jsonl(
    path: str | Path,
    trajectories: Iterable[Trajectory],
) -> int:
    """把多条Trajectory原子写入UTF-8 JSONL并返回条数。

    临时文件与目标文件位于同一目录，全部轨迹成功序列化且``fsync``完成后，
    才使用``os.replace``一次性替换目标文件。若迭代或写入中途失败，旧目标
    文件保持不变，临时文件也会被清理。

    父目录必须已经存在，避免底层存储函数悄悄创建拼写错误的输出路径。
    """
    destination = Path(path)
    if not destination.parent.is_dir():
        raise FileNotFoundError(
            f"trajectory output directory does not exist: {destination.parent}"
        )
    if not isinstance(trajectories, Iterable):
        raise TypeError("trajectories must be an iterable of Trajectory objects.")

    temporary_path: Path | None = None
    count = 0
    try:
        # 必须放在目标目录内，才能保证replace不跨文件系统并保持原子性。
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
                if not isinstance(trajectory, Trajectory):
                    raise TypeError(
                        f"trajectories[{index}] must be a Trajectory."
                    )
                stream.write(trajectory.to_json())
                stream.write("\n")
                count += 1
            stream.flush()
            os.fsync(stream.fileno())

        os.replace(temporary_path, destination)
        temporary_path = None
        return count
    finally:
        # 正常replace后路径已不存在；异常路径则删除不完整的临时文件。
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def iter_trajectories_jsonl(path: str | Path) -> Iterator[Trajectory]:
    """逐行读取JSONL，并把每一行严格恢复为Trajectory。

    返回Iterator而不是一次性list，后续读取数万条SFT或Rollout轨迹时不需要
    把整个文件同时放入内存。空行、重复JSON字段、非标准常量、语法错误和
    Payload约束错误都会携带准确行号抛出。
    """
    source = Path(path)
    with source.open("r", encoding="utf-8", newline="") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            if not raw_line.strip():
                raise TrajectoryJsonlError(source, line_number, "blank line")
            try:
                payload = json.loads(
                    raw_line,
                    object_pairs_hook=_unique_json_object,
                    parse_constant=_reject_non_standard_constant,
                )
            except ValueError as error:
                raise TrajectoryJsonlError(
                    source,
                    line_number,
                    f"invalid JSON: {error}",
                ) from error

            try:
                yield trajectory_from_payload(payload)
            except (TypeError, ValueError) as error:
                raise TrajectoryJsonlError(
                    source,
                    line_number,
                    f"invalid trajectory payload: {error}",
                ) from error
