"""HotpotQA 答案标准化、Exact Match 和 Token-level F1 指标。

实现遵循 HotpotQA 官方评测脚本的文本处理顺序：转小写、删除 ASCII
标点、删除英文冠词 ``a/an/the``，最后合并多余空白。统一标准化可以避免
模型仅因大小写或表面格式不同而被判错。
"""

from collections import Counter
import re
import string


_ARTICLES_PATTERN = re.compile(r"\b(a|an|the)\b")
_PUNCTUATION = set(string.punctuation)
_SPECIAL_ANSWERS = {"yes", "no", "noanswer"}
_ZERO_F1 = (0.0, 0.0, 0.0)


def normalize_answer(answer: str) -> str:
    """将答案转换为 HotpotQA 官方 EM/F1 使用的规范形式。

    输入和输出都是字符串。例如 ``" The Eiffel Tower! "`` 会变为
    ``"eiffel tower"``。这里只删除 ASCII 标点，因此处理其他语言或
    Unicode 标点时不能假设它们也会被移除。
    """
    if not isinstance(answer, str):
        raise TypeError("answer must be a string.")

    lower_answer = answer.lower()
    without_punctuation = "".join(
        character
        for character in lower_answer
        if character not in _PUNCTUATION
    )
    without_articles = _ARTICLES_PATTERN.sub(" ", without_punctuation)
    return " ".join(without_articles.split())


def exact_match_score(prediction: str, gold_answer: str) -> bool:
    """判断预测答案与金标准答案在规范化后是否完全相同。"""
    return normalize_answer(prediction) == normalize_answer(gold_answer)


def answer_f1_score(
    prediction: str,
    gold_answer: str,
) -> tuple[float, float, float]:
    """计算答案的 Token-level F1、Precision 和 Recall。

    返回顺序与 HotpotQA 官方脚本一致，为 ``(f1, precision, recall)``。
    Token 通过空格切分，并使用 ``Counter`` 多重集合交集，因此重复词只按
    预测和金标准中的较小出现次数计为匹配。

    ``yes/no/noanswer`` 是互斥类别答案：只要其中一侧属于这些类别且两侧
    不完全相同，三项指标都直接记为 0，避免 ``"yes indeed"`` 仅凭共享
    ``yes`` Token 获得部分分数。
    """
    normalized_prediction = normalize_answer(prediction)
    normalized_gold = normalize_answer(gold_answer)

    if (
        normalized_prediction in _SPECIAL_ANSWERS
        or normalized_gold in _SPECIAL_ANSWERS
    ) and normalized_prediction != normalized_gold:
        return _ZERO_F1

    prediction_tokens = normalized_prediction.split()
    gold_tokens = normalized_gold.split()
    common_tokens = Counter(prediction_tokens) & Counter(gold_tokens)
    matching_token_count = sum(common_tokens.values())

    # 该分支也覆盖一侧或两侧标准化后为空的情况，避免出现除零错误。
    if matching_token_count == 0:
        return _ZERO_F1

    precision = matching_token_count / len(prediction_tokens)
    recall = matching_token_count / len(gold_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return f1, precision, recall
