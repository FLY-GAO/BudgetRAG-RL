import unittest

from budgetrag.datasets.splits import create_split_ids


class CreateSplitIdsTest(unittest.TestCase):
    """验证固定划分的确定性、互斥性、完整性和错误输入处理。"""
    def test_is_deterministic_and_input_order_independent(self) -> None:
        train_ids = ["train-4", "train-1", "train-3", "train-2", "train-0"]
        test_ids = ["test-2", "test-1"]

        first = create_split_ids(
            train_ids,
            test_ids,
            namespace="test-split-v1",
            debug_size=1,
            validation_size=2,
        )
        second = create_split_ids(
            reversed(train_ids),
            reversed(test_ids),
            namespace="test-split-v1",
            debug_size=1,
            validation_size=2,
        )

        self.assertEqual(first, second)

    def test_creates_disjoint_splits_with_expected_sizes(self) -> None:
        train_ids = [f"train-{index}" for index in range(10)]
        test_ids = [f"test-{index}" for index in range(3)]

        splits = create_split_ids(
            train_ids,
            test_ids,
            namespace="test-split-v1",
            debug_size=2,
            validation_size=3,
        )

        self.assertEqual(
            {name: len(ids) for name, ids in splits.items()},
            {"debug": 2, "train": 5, "validation": 3, "test": 3},
        )
        split_sets = {name: set(ids) for name, ids in splits.items()}
        split_names = list(split_sets)
        for index, left_name in enumerate(split_names):
            for right_name in split_names[index + 1 :]:
                self.assertTrue(split_sets[left_name].isdisjoint(split_sets[right_name]))

        self.assertEqual(
            split_sets["debug"] | split_sets["train"] | split_sets["validation"],
            set(train_ids),
        )
        self.assertEqual(split_sets["test"], set(test_ids))

    def test_rejects_duplicate_or_overlapping_ids(self) -> None:
        with self.assertRaisesRegex(ValueError, "unique"):
            create_split_ids(
                ["duplicate", "duplicate"],
                ["test"],
                namespace="test-split-v1",
                debug_size=0,
                validation_size=0,
            )

        with self.assertRaisesRegex(ValueError, "overlap"):
            create_split_ids(
                ["shared"],
                ["shared"],
                namespace="test-split-v1",
                debug_size=0,
                validation_size=0,
            )

    def test_rejects_invalid_configuration(self) -> None:
        with self.assertRaisesRegex(ValueError, "namespace"):
            create_split_ids(
                ["train"],
                ["test"],
                namespace="",
                debug_size=0,
                validation_size=0,
            )

        with self.assertRaisesRegex(ValueError, "exceed"):
            create_split_ids(
                ["train"],
                ["test"],
                namespace="test-split-v1",
                debug_size=1,
                validation_size=1,
            )


if __name__ == "__main__":
    unittest.main()
