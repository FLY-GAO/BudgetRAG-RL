import unittest
from unittest.mock import patch

import torch
from transformers import BatchEncoding

from budgetrag.agents.qwen import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    GenerationResult,
    QwenGenerator,
)


class FakeTokenizer:
    eos_token_id = 99

    def __init__(self) -> None:
        self.messages = None
        self.prompt = None

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize,
        add_generation_prompt,
    ):
        self.messages = messages
        self.asserted_template_arguments = (
            tokenize,
            add_generation_prompt,
        )
        return "rendered chat prompt"

    def __call__(self, prompt, *, return_tensors):
        self.prompt = prompt
        self.return_tensors = return_tensors
        return BatchEncoding(
            {
                "input_ids": torch.tensor([[10, 11, 12]]),
                "attention_mask": torch.tensor([[1, 1, 1]]),
            }
        )

    def decode(self, token_ids, *, skip_special_tokens):
        self.decoded_token_ids = token_ids.tolist()
        self.skip_special_tokens = skip_special_tokens
        return '  {"action":"search","query":"Ed Wood"}\n'

    def encode(self, text, *, add_special_tokens):
        self.encoded_text = text
        self.encode_add_special_tokens = add_special_tokens
        return [31, 32, 33, 34]


class FakeModel:
    def __init__(self) -> None:
        self.parameter = torch.nn.Parameter(torch.zeros(1))
        self.eval_called = False

    def parameters(self):
        yield self.parameter

    def eval(self):
        self.eval_called = True
        return self

    def generate(self, **kwargs):
        self.generate_arguments = kwargs
        suffix = torch.tensor([[20, 21, 99]])
        return torch.cat([kwargs["input_ids"], suffix], dim=1)


class QwenGeneratorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tokenizer = FakeTokenizer()
        self.model = FakeModel()
        self.generator = QwenGenerator(
            self.tokenizer,  # type: ignore[arg-type]
            self.model,  # type: ignore[arg-type]
        )
        self.messages = [
            {"role": "system", "content": "Return JSON."},
            {"role": "user", "content": "Choose an action."},
        ]

    def test_generates_only_new_tokens_and_records_token_cost(self) -> None:
        result = self.generator.generate(self.messages, max_new_tokens=8)

        self.assertTrue(self.model.eval_called)
        self.assertEqual(self.tokenizer.prompt, "rendered chat prompt")
        self.assertEqual(self.tokenizer.decoded_token_ids, [20, 21, 99])
        self.assertTrue(self.tokenizer.skip_special_tokens)
        self.assertEqual(
            result,
            GenerationResult(
                raw_text='{"action":"search","query":"Ed Wood"}',
                input_token_count=3,
                generated_token_count=3,
            ),
        )
        self.assertFalse(self.model.generate_arguments["do_sample"])
        self.assertEqual(self.model.generate_arguments["max_new_tokens"], 8)
        self.assertEqual(self.model.generate_arguments["pad_token_id"], 99)

    def test_rejects_invalid_messages_and_generation_limit(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            self.generator.generate([])
        with self.assertRaisesRegex(ValueError, "exactly role and content"):
            self.generator.generate([{"role": "user"}])  # type: ignore[list-item]
        with self.assertRaisesRegex(ValueError, "unsupported role"):
            self.generator.generate(
                [{"role": "assistant", "content": "text"}],  # type: ignore[list-item]
            )
        with self.assertRaisesRegex(ValueError, "must be positive"):
            self.generator.generate(self.messages, max_new_tokens=0)

    def test_counts_plain_text_tokens_without_special_tokens(self) -> None:
        count = self.generator.count_text_tokens("retrieved context")

        self.assertEqual(count, 4)
        self.assertEqual(self.tokenizer.encoded_text, "retrieved context")
        self.assertFalse(self.tokenizer.encode_add_special_tokens)
        with self.assertRaisesRegex(TypeError, "text must be a string"):
            self.generator.count_text_tokens(123)  # type: ignore[arg-type]

    def test_from_pretrained_uses_fixed_revision_and_single_device_map(self) -> None:
        tokenizer = FakeTokenizer()
        model = FakeModel()
        with (
            patch("budgetrag.agents.qwen.torch.cuda.is_available", return_value=True),
            patch(
                "budgetrag.agents.qwen.AutoTokenizer.from_pretrained",
                return_value=tokenizer,
            ) as tokenizer_loader,
            patch(
                "budgetrag.agents.qwen.AutoModelForCausalLM.from_pretrained",
                return_value=model,
            ) as model_loader,
        ):
            generator = QwenGenerator.from_pretrained()

        tokenizer_loader.assert_called_once_with(
            DEFAULT_MODEL_ID,
            revision=DEFAULT_MODEL_REVISION,
            local_files_only=True,
        )
        model_loader.assert_called_once_with(
            DEFAULT_MODEL_ID,
            revision=DEFAULT_MODEL_REVISION,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
        )
        self.assertIs(generator.tokenizer, tokenizer)
        self.assertIs(generator.model, model)


if __name__ == "__main__":
    unittest.main()
