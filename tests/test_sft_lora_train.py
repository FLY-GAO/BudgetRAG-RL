import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from budgetrag.training.sft_collator import SFTDataCollator

from scripts.run_sft_lora_train import (
    BF16_RELOAD_LOSS_TOLERANCE,
    ModelFeatureDataset,
    _fixed_subset_loss,
    _reload_eval_arguments,
    _losses_match,
    load_train_spec,
)


class SFTLoRATrainTest(unittest.TestCase):
    def test_reload_trainer_preserves_training_evaluation_protocol(self) -> None:
        spec = load_train_spec(Path("configs/training/sft_lora_train_v1.json"))
        with patch("scripts.run_sft_lora_train.TrainingArguments") as factory:
            _reload_eval_arguments(spec, Path("outputs/training/test"), 0)
        kwargs = factory.call_args.kwargs
        self.assertTrue(kwargs["bf16"])
        self.assertFalse(kwargs["bf16_full_eval"])
        self.assertTrue(kwargs["average_tokens_across_devices"])
        self.assertEqual(kwargs["per_device_eval_batch_size"], 1)

    def test_model_feature_dataset_returns_independent_copies(self) -> None:
        dataset = ModelFeatureDataset(
            [{"input_ids": [1, 2], "attention_mask": [1, 1], "labels": [-100, 2]}]
        )
        first = dataset[0]
        first["input_ids"][0] = 99
        self.assertEqual(dataset[0]["input_ids"], [1, 2])

    def test_loads_checked_formal_config(self) -> None:
        config_path = Path("configs/training/sft_lora_train_v1.json")
        spec = load_train_spec(config_path)
        self.assertEqual(spec.training["expected_world_size"], 3)
        self.assertEqual(spec.data["max_length"], 4096)
        self.assertEqual(spec.output_dir, Path("outputs/training/sft_lora_train_v1"))

    def test_rejects_unsafe_output_before_training(self) -> None:
        source = json.loads(
            Path("configs/training/sft_lora_train_v1.json").read_text(encoding="utf-8")
        )
        source["output_dir"] = "../outside"
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "config.json"
            path.write_text(json.dumps(source), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "inside outputs/training"):
                load_train_spec(path)

    def test_bf16_reload_check_uses_small_explicit_tolerance(self) -> None:
        self.assertEqual(BF16_RELOAD_LOSS_TOLERANCE, 1e-6)
        self.assertTrue(_losses_match(0.0307, 0.03070001))
        self.assertFalse(_losses_match(0.0307, 0.0309))

    def test_reload_evaluation_enters_bf16_autocast(self) -> None:
        class PrecisionProbe(torch.nn.Module):
            def forward(self, **kwargs: object) -> SimpleNamespace:
                # 在CPU上检查上下文合同，不依赖GPU也能防止遗漏autocast的回归。
                self.autocast_enabled = torch.is_autocast_enabled("cpu")
                self.autocast_dtype = torch.get_autocast_dtype("cpu")
                return SimpleNamespace(loss=torch.tensor(0.5))

        model = PrecisionProbe()
        dataset = ModelFeatureDataset(
            [{"input_ids": [1, 2], "attention_mask": [1, 1], "labels": [-100, 2]}]
        )
        loss = _fixed_subset_loss(model, dataset, SFTDataCollator(0), 1, torch.device("cpu"))
        self.assertEqual(loss, 0.5)
        self.assertTrue(model.autocast_enabled)
        self.assertEqual(model.autocast_dtype, torch.bfloat16)
        self.assertTrue(model.training)


if __name__ == "__main__":
    unittest.main()
