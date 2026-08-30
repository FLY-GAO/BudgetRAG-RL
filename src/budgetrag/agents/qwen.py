"""固定版本Qwen模型的可复用、确定性文本生成接口。"""

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from budgetrag.agents.prompting import ChatMessage


DEFAULT_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_MODEL_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """保存原始模型输出和本次生成的Token成本。"""

    raw_text: str
    input_token_count: int
    generated_token_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.raw_text, str):
            raise TypeError("raw_text must be a string.")
        for field_name, value in (
            ("input_token_count", self.input_token_count),
            ("generated_token_count", self.generated_token_count),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an integer.")
            if value < 0:
                raise ValueError(f"{field_name} must not be negative.")


def _validate_messages(messages: Sequence[ChatMessage]) -> None:
    """在进入Tokenizer前检查消息边界，尽早暴露调用方编程错误。"""
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
        raise TypeError("messages must be a non-empty sequence of chat messages.")
    if not messages:
        raise ValueError("messages must not be empty.")
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            raise ValueError(
                f"messages[{index}] must contain exactly role and content."
            )
        if message["role"] not in {"system", "user"}:
            raise ValueError(f"messages[{index}] has an unsupported role.")
        if not isinstance(message["content"], str) or not message["content"]:
            raise ValueError(f"messages[{index}].content must not be empty.")


class QwenGenerator:
    """加载一次Qwen，并为多步Agent重复执行确定性生成。"""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        model: PreTrainedModel,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        model_revision: str = DEFAULT_MODEL_REVISION,
    ) -> None:
        self.tokenizer = tokenizer
        self.model = model
        self.model_id = model_id
        self.model_revision = model_revision
        self.model.eval()

        try:
            self.device = next(self.model.parameters()).device
        except StopIteration as error:
            raise ValueError("model must contain at least one parameter.") from error

    @classmethod
    def from_pretrained(
        cls,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        model_revision: str = DEFAULT_MODEL_REVISION,
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        local_files_only: bool = True,
        adapter_path: str | Path | None = None,
    ) -> "QwenGenerator":
        """从固定revision加载Tokenizer和单设备Causal LM。

        物理GPU由进程启动前的``CUDA_VISIBLE_DEVICES``选择；类内部只使用
        进程可见的逻辑设备，例如``cuda:0``，避免把共享服务器卡号写死。
        """
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string.")
        if not isinstance(model_revision, str) or not model_revision.strip():
            raise ValueError("model_revision must be a non-empty string.")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-empty string.")
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for a CUDA Qwen device.")

        # Adapter不是完整模型：先检查它属于哪个基础模型，再加载基础权重。
        # 错路径必须立即失败，不能悄悄退回未微调模型并标记成SFT结果。
        if adapter_path is not None:
            adapter_path = Path(adapter_path).resolve()
            adapter_config = json.loads(
                (adapter_path / "adapter_config.json").read_text(encoding="utf-8")
            )
            if adapter_config.get("base_model_name_or_path") != model_id:
                raise ValueError("Adapter base model does not match model_id.")
            if adapter_config.get("revision") not in (None, model_revision):
                raise ValueError("Adapter revision does not match model_revision.")
            if not (adapter_path / "adapter_model.safetensors").is_file():
                raise FileNotFoundError("Adapter safetensors weights are missing.")

        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            revision=model_revision,
            local_files_only=local_files_only,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=model_revision,
            local_files_only=local_files_only,
            dtype=dtype,
            device_map={"": device},
        )
        if adapter_path is not None:
            from peft import PeftModel

            # 保持基础权重BF16、LoRA FP32；不merge，不修改已保存的Adapter。
            model = PeftModel.from_pretrained(
                model, str(adapter_path), is_trainable=False,
                local_files_only=True, autocast_adapter_dtype=True,
            )
        return cls(
            tokenizer,
            model,
            model_id=model_id,
            model_revision=model_revision,
        )

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_new_tokens: int = 256,
    ) -> GenerationResult:
        """根据Chat消息贪心生成一次，并只返回模型新增的文本。

        输出不会在这里解析或修补：非法JSON也是Agent的真实行为，必须原样
        交给M3 Action Parser记录。``generated_token_count``包含模型产生的
        特殊结束Token，而``raw_text``解码时会隐藏这些特殊Token。
        """
        _validate_messages(messages)
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
            raise TypeError("max_new_tokens must be an integer.")
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive.")
        if self.tokenizer.eos_token_id is None:
            raise ValueError("tokenizer must define eos_token_id.")

        # tokenize=False后再统一调用Tokenizer，与已有Smoke Test保持同一路径。
        prompt = self.tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=True,
        )
        if not isinstance(prompt, str):
            raise TypeError("chat template must return a string prompt.")
        model_inputs = self.tokenizer(prompt, return_tensors="pt")
        model_inputs = model_inputs.to(self.device)
        input_ids = model_inputs["input_ids"]
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("QwenGenerator currently requires one input sequence.")
        input_token_count = input_ids.shape[-1]

        # 与训练时的混合精度一致；同一开关也用于无Adapter对照，避免精度混杂。
        with torch.inference_mode(), torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.device.type == "cuda",
        ):
            output_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        if output_ids.ndim != 2 or output_ids.shape[0] != 1:
            raise ValueError("model.generate must return one output sequence.")
        if output_ids.shape[-1] < input_token_count:
            raise ValueError("generated sequence is shorter than the input.")

        # Causal LM输出包含“原Prompt + 新Token”，切片后才是本轮Action文本。
        new_token_ids = output_ids[0, input_token_count:]
        raw_text = self.tokenizer.decode(
            new_token_ids,
            skip_special_tokens=True,
        ).strip()
        return GenerationResult(
            raw_text=raw_text,
            input_token_count=input_token_count,
            generated_token_count=new_token_ids.shape[-1],
        )

    def count_text_tokens(self, text: str) -> int:
        """使用当前模型的Tokenizer统计一段普通文本的Token数量。

        这里关闭BOS/EOS等特殊Token，只统计文本自身。Fixed RAG用它计算实际
        放进Prompt的Retrieved Context成本，避免把BM25词数误当成模型Token。
        """
        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not isinstance(token_ids, list) or any(
            isinstance(token_id, bool) or not isinstance(token_id, int)
            for token_id in token_ids
        ):
            raise TypeError("tokenizer.encode must return a list of integer IDs.")
        return len(token_ids)
