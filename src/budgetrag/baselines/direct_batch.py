"""Direct LLM的小批量生成、生成后Gold连接和汇总指标。"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from statistics import fmean

from budgetrag.baselines.direct import (
    DirectBaselineConfig,
    DirectBaselineResult,
    DirectGenerator,
    run_direct_baseline,
)
from budgetrag.evaluation.answer_metrics import answer_f1_score, exact_match_score


@dataclass(frozen=True, slots=True)
class DirectGenerationInput:
    """Direct生成阶段允许接收的全部动态输入，不包含Gold或Context。"""

    sample_id: str
    question: str

    def __post_init__(self) -> None:
        for field_name, value in (
            ("sample_id", self.sample_id),
            ("question", self.question),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string.")
            object.__setattr__(self, field_name, value.strip())


@dataclass(frozen=True, slots=True)
class DirectSampleMetrics:
    """生成完成后，一条Direct预测对应的Answer指标。"""

    sample_id: str
    exact_match: bool
    f1: float
    precision: float
    recall: float

    def __post_init__(self) -> None:
        if not isinstance(self.sample_id, str) or not self.sample_id.strip():
            raise ValueError("sample_id must be a non-empty string.")
        object.__setattr__(self, "sample_id", self.sample_id.strip())
        if not isinstance(self.exact_match, bool):
            raise TypeError("exact_match must be a bool.")
        for field_name, value in (
            ("f1", self.f1),
            ("precision", self.precision),
            ("recall", self.recall),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{field_name} must be a number.")
            if not isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{field_name} must be finite and between 0 and 1.")

    def to_payload(self) -> dict[str, object]:
        """输出不含Gold文本的逐样本指标对象。"""
        return {
            "sample_id": self.sample_id,
            "answer_em": int(self.exact_match),
            "answer_f1": self.f1,
            "answer_precision": self.precision,
            "answer_recall": self.recall,
        }


@dataclass(frozen=True, slots=True)
class DirectBatchEvaluation:
    """同一配置的一批Direct预测、逐样本指标和派生汇总。"""

    results: tuple[DirectBaselineResult, ...]
    sample_metrics: tuple[DirectSampleMetrics, ...]
    config: DirectBaselineConfig

    def __post_init__(self) -> None:
        if not isinstance(self.results, tuple) or not self.results:
            raise ValueError("results must be a non-empty tuple.")
        if not isinstance(self.sample_metrics, tuple):
            raise TypeError("sample_metrics must be a tuple.")
        if not isinstance(self.config, DirectBaselineConfig):
            raise TypeError("config must be a DirectBaselineConfig.")
        if any(not isinstance(result, DirectBaselineResult) for result in self.results):
            raise TypeError("every result must be a DirectBaselineResult.")
        if any(
            not isinstance(metrics, DirectSampleMetrics)
            for metrics in self.sample_metrics
        ):
            raise TypeError("every metric must be a DirectSampleMetrics.")

        result_ids = tuple(result.sample_id for result in self.results)
        metric_ids = tuple(metrics.sample_id for metrics in self.sample_metrics)
        if len(result_ids) != len(set(result_ids)):
            raise ValueError("Direct batch sample IDs must be unique.")
        if metric_ids != result_ids:
            raise ValueError("sample metrics must match result order exactly.")
        if any(result.config != self.config for result in self.results):
            raise ValueError("every Direct result must use the batch config.")

    @property
    def sample_count(self) -> int:
        return len(self.results)

    @property
    def valid_prediction_count(self) -> int:
        return sum(result.is_valid for result in self.results)

    @property
    def error_count(self) -> int:
        return self.sample_count - self.valid_prediction_count

    @property
    def reached_generation_limit_count(self) -> int:
        """统计达到生成Token上限的样本，不把它们自动视为错误或截断。"""
        return sum(result.reached_generation_limit for result in self.results)

    @property
    def mean_answer_em(self) -> float:
        return fmean(metrics.exact_match for metrics in self.sample_metrics)

    @property
    def mean_answer_f1(self) -> float:
        return fmean(metrics.f1 for metrics in self.sample_metrics)

    @property
    def mean_answer_precision(self) -> float:
        return fmean(metrics.precision for metrics in self.sample_metrics)

    @property
    def mean_answer_recall(self) -> float:
        return fmean(metrics.recall for metrics in self.sample_metrics)

    @property
    def total_input_tokens(self) -> int:
        return sum(result.input_token_count for result in self.results)

    @property
    def total_generated_tokens(self) -> int:
        return sum(result.generated_token_count for result in self.results)

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_generated_tokens

    @property
    def mean_total_tokens(self) -> float:
        return self.total_tokens / self.sample_count

    def to_summary_payload(self) -> dict[str, object]:
        """生成不含Gold和原始预测的批次汇总，详细预测另存JSONL。"""
        return {
            "schema_version": 1,
            "method": "direct_llm",
            "config": self.config.to_payload(),
            "sample_ids": [result.sample_id for result in self.results],
            "statistics": {
                "sample_count": self.sample_count,
                "valid_prediction_count": self.valid_prediction_count,
                "error_count": self.error_count,
                "answer": {
                    "mean_em": self.mean_answer_em,
                    "mean_f1": self.mean_answer_f1,
                    "mean_precision": self.mean_answer_precision,
                    "mean_recall": self.mean_answer_recall,
                },
                "tokens": {
                    "total_input": self.total_input_tokens,
                    "total_generated": self.total_generated_tokens,
                    "total": self.total_tokens,
                    "mean_total": self.mean_total_tokens,
                    "reached_generation_limit_count": (
                        self.reached_generation_limit_count
                    ),
                },
            },
        }


def run_direct_batch(
    inputs: Sequence[DirectGenerationInput],
    generator: DirectGenerator,
    *,
    config: DirectBaselineConfig,
) -> tuple[DirectBaselineResult, ...]:
    """使用同一个Generator按固定输入顺序逐条执行Direct预测。"""
    if isinstance(inputs, (str, bytes)) or not isinstance(inputs, Sequence):
        raise TypeError("inputs must be a sequence of DirectGenerationInput.")
    if not inputs:
        raise ValueError("inputs must not be empty.")
    if not isinstance(config, DirectBaselineConfig):
        raise TypeError("config must be a DirectBaselineConfig.")
    if any(not isinstance(item, DirectGenerationInput) for item in inputs):
        raise TypeError("every input must be a DirectGenerationInput.")
    sample_ids = [item.sample_id for item in inputs]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Direct batch sample IDs must be unique.")

    return tuple(
        run_direct_baseline(
            item.sample_id,
            item.question,
            generator,
            config=config,
        )
        for item in inputs
    )


def evaluate_direct_batch(
    results: Sequence[DirectBaselineResult],
    gold_answers: Mapping[str, str],
) -> DirectBatchEvaluation:
    """在生成结束后按sample_id连接Gold，并计算逐样本与汇总Answer指标。"""
    if isinstance(results, (str, bytes)) or not isinstance(results, Sequence):
        raise TypeError("results must be a sequence of DirectBaselineResult.")
    if not results:
        raise ValueError("results must not be empty.")
    if any(not isinstance(result, DirectBaselineResult) for result in results):
        raise TypeError("every result must be a DirectBaselineResult.")
    if not isinstance(gold_answers, Mapping):
        raise TypeError("gold_answers must be a sample_id-to-answer mapping.")

    result_ids = [result.sample_id for result in results]
    if len(result_ids) != len(set(result_ids)):
        raise ValueError("Direct batch sample IDs must be unique.")
    gold_ids = set(gold_answers)
    if gold_ids != set(result_ids):
        missing = sorted(set(result_ids) - gold_ids)
        extra = sorted(gold_ids - set(result_ids))
        raise ValueError(
            f"Gold sample IDs mismatch; missing={missing}, extra={extra}."
        )
    if any(
        not isinstance(gold_answers[sample_id], str)
        or not gold_answers[sample_id].strip()
        for sample_id in result_ids
    ):
        raise ValueError("every Gold answer must be a non-empty string.")

    config = results[0].config
    if any(result.config != config for result in results):
        raise ValueError("all Direct results must use the same config.")

    sample_metrics: list[DirectSampleMetrics] = []
    for result in results:
        # 空输出作为空预测进入官方Answer指标，因此自然得到0分。
        prediction = result.predicted_answer or ""
        gold_answer = gold_answers[result.sample_id]
        f1, precision, recall = answer_f1_score(prediction, gold_answer)
        sample_metrics.append(
            DirectSampleMetrics(
                sample_id=result.sample_id,
                exact_match=exact_match_score(prediction, gold_answer),
                f1=f1,
                precision=precision,
                recall=recall,
            )
        )

    return DirectBatchEvaluation(
        results=tuple(results),
        sample_metrics=tuple(sample_metrics),
        config=config,
    )
