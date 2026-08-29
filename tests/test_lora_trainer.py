import unittest
from types import SimpleNamespace

import torch

from budgetrag.training.lora_trainer import (
    evaluate_mean_loss,
    run_gradient_accumulation_step,
)


class ToyCausalLM(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.0))
        self.forward_count = 0

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        *,
        use_cache: bool,
    ) -> object:
        del attention_mask, use_cache
        self.forward_count += 1
        prediction = self.weight * input_ids.float()
        loss = torch.mean((prediction - labels.float()) ** 2)
        return SimpleNamespace(loss=loss)


def build_batch(target: int) -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.tensor([[1]], dtype=torch.long),
        "attention_mask": torch.tensor([[1]], dtype=torch.long),
        "labels": torch.tensor([[target]], dtype=torch.long),
    }


class LoRATrainerTest(unittest.TestCase):
    def test_accumulates_mean_gradient_and_updates_once(self) -> None:
        model = ToyCausalLM()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

        metrics = run_gradient_accumulation_step(
            model,
            [build_batch(2), build_batch(4)],
            optimizer,
            max_grad_norm=100.0,
        )

        # 两项Loss为4和16，平均Loss为10；平均梯度为-6，因此w更新到0.6。
        self.assertAlmostEqual(metrics.mean_loss, 10.0)
        self.assertAlmostEqual(metrics.gradient_norm_before_clip, 6.0)
        self.assertAlmostEqual(model.weight.item(), 0.6, places=6)
        self.assertEqual(metrics.micro_batch_count, 2)
        self.assertEqual(metrics.supervised_token_count, 2)
        self.assertEqual(model.forward_count, 2)

    def test_evaluation_uses_mean_loss_and_restores_training_mode(self) -> None:
        model = ToyCausalLM()
        model.train()

        loss = evaluate_mean_loss(model, [build_batch(2), build_batch(4)])

        self.assertAlmostEqual(loss, 10.0)
        self.assertTrue(model.training)
        self.assertEqual(model.forward_count, 2)

    def test_rejects_empty_or_unsupervised_batches(self) -> None:
        model = ToyCausalLM()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        with self.assertRaises(ValueError):
            run_gradient_accumulation_step(
                model,
                [],
                optimizer,
                max_grad_norm=1.0,
            )
        unsupervised = build_batch(-100)
        with self.assertRaises(ValueError):
            evaluate_mean_loss(model, [unsupervised])


if __name__ == "__main__":
    unittest.main()
