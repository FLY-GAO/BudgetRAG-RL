from typing import Any

from datasets import load_dataset

# 这四个常量共同固定数据来源，避免数据仓库更新后得到不同样本。
DATASET_ID = "hotpotqa/hotpot_qa"
DATASET_CONFIG = "distractor"
DATASET_SPLIT = "validation"
DATASET_REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"

def load_first_sample() -> dict[str, Any]:
    """流式读取固定版本 Validation Split 的第一条样本。

    Streaming 模式不会预先下载完整数据集，适合快速确认字段结构；返回值
    是包含问题、答案、候选文档和金标准证据的嵌套字典。
    """
    dataset = load_dataset(
        path=DATASET_ID,
        name=DATASET_CONFIG,
        split=DATASET_SPLIT,
        revision=DATASET_REVISION,
        streaming=True,
    )
    return next(iter(dataset))


def build_supporting_fact_ids(sample: dict[str, Any]) -> set[tuple[str, int]]:
    """把并行的标题/句号列表配对为可快速查询的证据坐标集合。

    每个证据坐标形如 ``(文档标题, 文档内句子编号)``。使用集合便于后续
    判断某个 Context 句子是否为 Gold Evidence，也与 Evidence 指标的集合
    运算保持一致。
    """
    supporting_facts = sample["supporting_facts"]
    return set(
        zip(
            supporting_facts["title"],
            supporting_facts["sent_id"],
            strict=True,
        )
    )


def main() -> None:
    """打印第一条样本的摘要、文档角色和金标准证据句子。"""
    sample = load_first_sample()
    supporting_fact_ids = build_supporting_fact_ids(sample)
    supporting_titles = {title for title, _ in supporting_fact_ids}
    context = sample["context"]

    print(f"dataset_id={DATASET_ID}")
    print(f"dataset_config={DATASET_CONFIG}")
    print(f"dataset_split={DATASET_SPLIT}")
    print(f"dataset_revision={DATASET_REVISION}")
    print(f"sample_id={sample['id']}")
    print(f"question={sample['question']}")
    print(f"answer={sample['answer']}")
    print(f"type={sample['type']}")
    print(f"level={sample['level']}")
    print(f"context_document_count={len(sample['context']['title'])}")
    print(f"supporting_fact_count={len(sample['supporting_facts']['title'])}")
    print("documents:")

    support_document_count = 0
    for title, sentences in zip(
        context["title"],
        context["sentences"],
        strict=True,
    ):
        is_support = title in supporting_titles
        role = "SUPPORT" if is_support else "DISTRACTOR"
        support_document_count += int(is_support)
        print(f"  [{role}] {title} ({len(sentences)} sentences)")

        for sent_id, sentence in enumerate(sentences):
            if (title, sent_id) in supporting_fact_ids:
                print(f"    GOLD sent_id={sent_id}: {sentence}")

    distractor_document_count = len(context["title"]) - support_document_count
    print(f"support_document_count={support_document_count}")
    print(f"distractor_document_count={distractor_document_count}")
    print("hotpotqa_inspection=PASS")


if __name__ == "__main__":
    main()
