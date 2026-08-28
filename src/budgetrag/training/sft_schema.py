"""Canonical SFT轨迹的来源包装、基础校验与稳定序列化。"""

import hashlib
import json
from dataclasses import dataclass, field
from enum import StrEnum

from budgetrag.environment.actions import serialize_action
from budgetrag.environment.episode import TerminationReason
from budgetrag.environment.loop import StepOutcome
from budgetrag.trajectories.schema import Trajectory
from budgetrag.trajectories.serialization import trajectory_from_payload


SFT_TRAJECTORY_SCHEMA_VERSION = 1
SFT_TRAJECTORY_ID_PREFIX = "sfttraj:v1:"


class SFTSplit(StrEnum):
    """允许产生训练监督信号的数据划分。"""

    TRAIN = "train"
    VALIDATION = "validation"


def _normalize_non_empty_text(value: object, field_name: str) -> str:
    """校验来源字符串，并统一清理两端空白。"""
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string.")
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} must not be empty.")
    return normalized


def _require_object(value: object, location: str) -> dict[str, object]:
    """把磁盘Payload收窄为普通字符串键对象。"""
    if not isinstance(value, dict) or any(
        not isinstance(key, str) for key in value
    ):
        raise TypeError(f"{location} must be an object with string keys.")
    return value


def _require_exact_fields(
    payload: dict[str, object],
    expected: set[str],
    location: str,
) -> None:
    """拒绝缺失或未知字段，防止新版数据被旧代码静默误读。"""
    actual = set(payload)
    if actual == expected:
        return
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    raise ValueError(
        f"{location} fields mismatch; missing={missing}, unexpected={extra}."
    )


@dataclass(frozen=True, slots=True)
class SFTSource:
    """记录一条SFT轨迹从哪里来、由哪版规则构造。

    ``sample_id``虽然也存在于Trajectory中，但这里有意保留一份用于交叉
    核对。它类似包裹上的运单号：两处不一致时宁可拒绝，也不能把错误来源
    的轨迹放进某个Split。
    """

    sample_id: str
    split: SFTSplit
    builder: str
    data_revision: str
    prompt_version: str

    def __post_init__(self) -> None:
        for field_name in (
            "sample_id",
            "builder",
            "data_revision",
            "prompt_version",
        ):
            normalized = _normalize_non_empty_text(
                getattr(self, field_name),
                field_name,
            )
            object.__setattr__(self, field_name, normalized)
        if not isinstance(self.split, SFTSplit):
            raise TypeError("split must be an SFTSplit.")

    def to_payload(self) -> dict[str, object]:
        """返回字段顺序稳定的来源对象。"""
        return {
            "sample_id": self.sample_id,
            "split": self.split.value,
            "builder": self.builder,
            "data_revision": self.data_revision,
            "prompt_version": self.prompt_version,
        }


def _validate_positive_demonstration(trajectory: Trajectory) -> None:
    """保证轨迹能作为Search/Answer正向示范，而不是失败日志。

    Gold正确率、证据质量和Query信息边界不属于基础Schema；它们需要由后续
    过滤器结合HotpotQA标签检查。这里仅固定与数据集无关的结构约束。
    """
    if not trajectory.steps:
        raise ValueError("canonical SFT trajectory must contain at least one step.")
    if trajectory.current_state.termination_reason != TerminationReason.ANSWERED:
        raise ValueError("canonical SFT trajectory must terminate with ANSWERED.")

    for index, step in enumerate(trajectory.steps):
        expected_outcome = (
            StepOutcome.ANSWERED
            if index == len(trajectory.steps) - 1
            else StepOutcome.SEARCHED
        )
        if step.outcome != expected_outcome or step.action is None:
            raise ValueError(
                "canonical SFT trajectory must contain only SEARCHED steps "
                "followed by one final ANSWERED step."
            )

        # SFT目标必须与推理协议共用同一个Serializer，避免同一动作出现多种
        # 空格或字段顺序，给模型制造无意义的格式变化。
        if step.raw_text != serialize_action(step.action):
            raise ValueError(
                f"trajectory.steps[{index}].raw_text is not canonical action JSON."
            )


def _identity_payload(
    source: SFTSource,
    trajectory: Trajectory,
) -> dict[str, object]:
    """返回参与内容寻址的事实字段，不把ID自身放入哈希。"""
    return {
        "schema_version": SFT_TRAJECTORY_SCHEMA_VERSION,
        "source": source.to_payload(),
        "trajectory": trajectory.to_payload(),
    }


def _build_trajectory_id(source: SFTSource, trajectory: Trajectory) -> str:
    """用规范JSON的SHA256生成确定性轨迹ID。"""
    canonical_json = json.dumps(
        _identity_payload(source, trajectory),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    return f"{SFT_TRAJECTORY_ID_PREFIX}{digest}"


@dataclass(frozen=True, slots=True)
class CanonicalSFTTrajectory:
    """一条可追溯、结构合法并可进入后续质量过滤的SFT轨迹。"""

    source: SFTSource
    trajectory: Trajectory
    schema_version: int = field(
        default=SFT_TRAJECTORY_SCHEMA_VERSION,
        init=False,
    )
    trajectory_id: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.source, SFTSource):
            raise TypeError("source must be an SFTSource.")
        if not isinstance(self.trajectory, Trajectory):
            raise TypeError("trajectory must be a Trajectory.")
        if self.source.sample_id != self.trajectory.sample_id:
            raise ValueError("source.sample_id must match trajectory.sample_id.")

        # 重新经过严格Payload恢复，可让包装层同时继承M3中跨字段的完整校验。
        rebuilt = trajectory_from_payload(self.trajectory.to_payload())
        if rebuilt != self.trajectory:
            raise ValueError("trajectory failed strict canonical reconstruction.")
        _validate_positive_demonstration(self.trajectory)
        object.__setattr__(
            self,
            "trajectory_id",
            _build_trajectory_id(self.source, self.trajectory),
        )

    def to_payload(self) -> dict[str, object]:
        """返回适合一行JSONL保存的版本化包装对象。"""
        return {
            "schema_version": self.schema_version,
            "trajectory_id": self.trajectory_id,
            "source": self.source.to_payload(),
            "trajectory": self.trajectory.to_payload(),
        }

    def to_json(self) -> str:
        """生成键顺序稳定的紧凑JSON，便于去重、校验和审计。"""
        return json.dumps(
            self.to_payload(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )


def canonical_sft_trajectory_from_payload(
    value: object,
) -> CanonicalSFTTrajectory:
    """从不可信Payload严格恢复Canonical SFT轨迹并验证内容ID。"""
    payload = _require_object(value, "canonical_sft_trajectory")
    _require_exact_fields(
        payload,
        {"schema_version", "trajectory_id", "source", "trajectory"},
        "canonical_sft_trajectory",
    )

    schema_version = payload["schema_version"]
    if isinstance(schema_version, bool) or not isinstance(schema_version, int):
        raise TypeError("schema_version must be an integer.")
    if schema_version != SFT_TRAJECTORY_SCHEMA_VERSION:
        raise ValueError(
            "unsupported SFT trajectory schema version: "
            f"{schema_version}; expected {SFT_TRAJECTORY_SCHEMA_VERSION}."
        )

    source_payload = _require_object(payload["source"], "source")
    _require_exact_fields(
        source_payload,
        {"sample_id", "split", "builder", "data_revision", "prompt_version"},
        "source",
    )
    split_value = source_payload["split"]
    if not isinstance(split_value, str):
        raise TypeError("source.split must be a string.")
    try:
        split = SFTSplit(split_value)
    except ValueError as error:
        raise ValueError(f"source.split is not allowed: {split_value}.") from error

    source = SFTSource(
        sample_id=source_payload["sample_id"],  # type: ignore[arg-type]
        split=split,
        builder=source_payload["builder"],  # type: ignore[arg-type]
        data_revision=source_payload["data_revision"],  # type: ignore[arg-type]
        prompt_version=source_payload["prompt_version"],  # type: ignore[arg-type]
    )
    trajectory = trajectory_from_payload(payload["trajectory"])
    canonical = CanonicalSFTTrajectory(source=source, trajectory=trajectory)

    trajectory_id = payload["trajectory_id"]
    if not isinstance(trajectory_id, str):
        raise TypeError("trajectory_id must be a string.")
    if trajectory_id != canonical.trajectory_id:
        raise ValueError("trajectory_id does not match canonical SFT content.")
    return canonical
