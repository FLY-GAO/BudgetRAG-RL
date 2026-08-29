import unittest

import torch

from budgetrag.training.sft_collator import SFTDataCollator
from budgetrag.training.sft_tokenization import IGNORE_INDEX


class SFTDataCollatorTest(unittest.TestCase):
    def test_right_pads_unequal_examples_to_batch_maximum(self) -> None:
        collator = SFTDataCollator(pad_token_id=151643)
        batch = collator(
            [
                {
                    "input_ids": [10, 11, 12],
                    "attention_mask": [1, 1, 1],
                    "labels": [IGNORE_INDEX, 11, 12],
                },
                {
                    "input_ids": [20, 21, 22, 23, 24],
                    "attention_mask": [1, 1, 1, 1, 1],
                    "labels": [IGNORE_INDEX, IGNORE_INDEX, 22, 23, 24],
                },
            ]
        )

        self.assertEqual(tuple(batch["input_ids"].shape), (2, 5))
        self.assertEqual(
            batch["input_ids"].tolist(),
            [[10, 11, 12, 151643, 151643], [20, 21, 22, 23, 24]],
        )
        self.assertEqual(
            batch["attention_mask"].tolist(),
            [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]],
        )
        self.assertEqual(
            batch["labels"].tolist(),
            [
                [IGNORE_INDEX, 11, 12, IGNORE_INDEX, IGNORE_INDEX],
                [IGNORE_INDEX, IGNORE_INDEX, 22, 23, 24],
            ],
        )
        self.assertTrue(
            all(tensor.dtype == torch.long for tensor in batch.values())
        )

    def test_padding_does_not_change_supervised_token_count(self) -> None:
        collator = SFTDataCollator(pad_token_id=151643)
        features = [
            {
                "input_ids": [1, 2],
                "attention_mask": [1, 1],
                "labels": [IGNORE_INDEX, 2],
            },
            {
                "input_ids": [3, 4, 5, 6],
                "attention_mask": [1, 1, 1, 1],
                "labels": [IGNORE_INDEX, 4, 5, 6],
            },
        ]
        expected_counts = [
            sum(label != IGNORE_INDEX for label in sample["labels"])
            for sample in features
        ]

        batch = collator(features)
        actual_counts = (batch["labels"] != IGNORE_INDEX).sum(dim=1).tolist()

        self.assertEqual(actual_counts, expected_counts)

    def test_rejects_empty_batch_and_invalid_pad_token_id(self) -> None:
        with self.assertRaises(TypeError):
            SFTDataCollator(pad_token_id=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            SFTDataCollator(pad_token_id=-1)
        with self.assertRaises(ValueError):
            SFTDataCollator(pad_token_id=0)([])

    def test_rejects_misaligned_or_already_padded_features(self) -> None:
        collator = SFTDataCollator(pad_token_id=151643)
        with self.assertRaises(ValueError):
            collator(
                [
                    {
                        "input_ids": [1, 2],
                        "attention_mask": [1],
                        "labels": [IGNORE_INDEX, 2],
                    }
                ]
            )
        with self.assertRaises(ValueError):
            collator(
                [
                    {
                        "input_ids": [1, 151643],
                        "attention_mask": [1, 0],
                        "labels": [1, IGNORE_INDEX],
                    }
                ]
            )


if __name__ == "__main__":
    unittest.main()
