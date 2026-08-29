import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_sft_lora_train import ModelFeatureDataset, load_train_spec


class SFTLoRATrainTest(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
