"""HotpotQA Supporting Fact 的句子级 Evidence 指标。"""

from collections.abc import Iterable
from typing import NamedTuple


EvidenceId = tuple[str, int]


class EvidenceScores(NamedTuple):
    """保存 Evidence EM、Precision、Recall 和 F1，避免误记返回值顺序。"""

    em: float
    precision: float
    recall: float
    f1: float


def evidence_scores(
    predicted_evidence: Iterable[EvidenceId],
    gold_evidence: Iterable[EvidenceId],
) -> EvidenceScores:
    """比较预测证据与金标准证据，计算句子级集合指标。

    证据 ID 必须是 ``(文档标题, 文档内句子编号)``。标题和编号都采用精确
    匹配，不进行大小写、标点或别名标准化。输入先转换为集合，因此重复引用
    同一证据不会重复增加 TP 或 FP，这与 HotpotQA 官方评测行为一致。

    当预测和 Gold 都为空时，两组集合完全相同，所以 EM 为 1；但没有任何
    正例可用于计算覆盖率，Precision、Recall 和 F1 按官方规则均为 0。
    """
    predicted_set = set(predicted_evidence)
    gold_set = set(gold_evidence)

    true_positive = len(predicted_set & gold_set)
    false_positive = len(predicted_set - gold_set)
    false_negative = len(gold_set - predicted_set)

    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    precision = (
        true_positive / precision_denominator
        if precision_denominator > 0
        else 0.0
    )
    recall = (
        true_positive / recall_denominator
        if recall_denominator > 0
        else 0.0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )
    em = 1.0 if false_positive + false_negative == 0 else 0.0
    return EvidenceScores(em=em, precision=precision, recall=recall, f1=f1)
