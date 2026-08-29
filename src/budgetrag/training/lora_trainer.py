"""LoRA SFT训练循环中可独立测试的梯度累积与Loss评价核心。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from budgetrag.training.sft_tokenization import IGNORE_INDEX


@dataclass(frozen=True, slots=True)
class OptimizerStepMetrics:
    """一次Optimizer更新对应的真实微批次数、Loss和梯度统计。"""

    micro_batch_count: int
    supervised_token_count: int
    mean_loss: float
    gradient_norm_before_clip: float


def _require_batches(
    batches: Sequence[dict[str, torch.Tensor]],
) -> None:
    if not isinstance(batches, (list, tuple)):
        raise TypeError("batches must be a list or tuple.")
    if not batches:
        raise ValueError("batches must not be empty.")
    for batch_index, batch in enumerate(batches):
        if not isinstance(batch, dict):
            raise TypeError(f"batches[{batch_index}] must be a dict.")
        if set(batch) != {"input_ids", "attention_mask", "labels"}:
            raise ValueError(
                f"batches[{batch_index}] must contain input_ids, "
                "attention_mask and labels."
            )
        shapes = {tuple(tensor.shape) for tensor in batch.values()}
        if len(shapes) != 1:
            raise ValueError(f"batches[{batch_index}] tensors must share one shape.")
        if any(tensor.dtype != torch.long for tensor in batch.values()):
            raise TypeError(f"batches[{batch_index}] tensors must use torch.long.")
        if not torch.any(batch["labels"] != IGNORE_INDEX):
            raise ValueError(f"batches[{batch_index}] has no supervised token.")


def _extract_finite_loss(outputs: object) -> torch.Tensor:
    loss = getattr(outputs, "loss", None)
    if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
        raise TypeError("model output must expose one scalar loss tensor.")
    if not torch.isfinite(loss):
        raise RuntimeError(f"model loss is not finite: {loss}")
    return loss


def run_gradient_accumulation_step(
    model: torch.nn.Module,
    batches: Sequence[dict[str, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    *,
    max_grad_norm: float,
) -> OptimizerStepMetrics:
    """累积所有微批次的平均梯度，并只执行一次Optimizer更新。

    每个微批次的Loss都除以微批次数后再``backward``，因此最终梯度对应
    各微批次Loss的算术平均，而不是随累积次数成倍放大。返回的mean_loss
    使用未缩放Loss，便于观察训练趋势。
    """
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a torch.nn.Module.")
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch optimizer.")
    if isinstance(max_grad_norm, bool) or not isinstance(max_grad_norm, (int, float)):
        raise TypeError("max_grad_norm must be numeric.")
    if not torch.isfinite(torch.tensor(float(max_grad_norm))) or max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be finite and positive.")
    _require_batches(batches)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_sum = 0.0
    supervised_token_count = 0
    accumulation_steps = len(batches)
    for batch in batches:
        outputs = model(**batch, use_cache=False)
        loss = _extract_finite_loss(outputs)
        loss_sum += loss.detach().float().item()
        supervised_token_count += int(
            (batch["labels"] != IGNORE_INDEX).sum().item()
        )
        (loss / accumulation_steps).backward()

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]
    if not trainable_parameters:
        raise RuntimeError("model has no trainable parameters.")
    if not any(parameter.grad is not None for parameter in trainable_parameters):
        raise RuntimeError("no trainable parameter received a gradient.")
    gradient_norm = torch.nn.utils.clip_grad_norm_(
        trainable_parameters,
        max_norm=float(max_grad_norm),
    )
    if not torch.isfinite(gradient_norm):
        raise RuntimeError("gradient norm is not finite.")
    optimizer.step()

    return OptimizerStepMetrics(
        micro_batch_count=accumulation_steps,
        supervised_token_count=supervised_token_count,
        mean_loss=loss_sum / accumulation_steps,
        gradient_norm_before_clip=gradient_norm.detach().float().item(),
    )


@torch.no_grad()
def evaluate_mean_loss(
    model: torch.nn.Module,
    batches: Sequence[dict[str, torch.Tensor]],
) -> float:
    """在关闭Dropout和梯度的条件下计算固定批次平均Loss。"""
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a torch.nn.Module.")
    _require_batches(batches)
    was_training = model.training
    model.eval()
    try:
        losses = [
            _extract_finite_loss(model(**batch, use_cache=False))
            .detach()
            .float()
            .item()
            for batch in batches
        ]
    finally:
        model.train(was_training)
    return sum(losses) / len(losses)
