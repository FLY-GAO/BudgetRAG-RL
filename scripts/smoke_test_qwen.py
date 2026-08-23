import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
MODEL_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"


def main() -> None:
    # 检查有没有GPU
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this smoke test.")

    # 清空“峰值显存”统计，以便在生成后获取准确的峰值显存使用量
    torch.cuda.reset_peak_memory_stats()

    # 加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        local_files_only=True,
    )

    # 准备问题
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant.",
        },
        {
            "role": "user",
            "content": "What is 2 + 3? Reply with only the number.",
        },
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    model_inputs = tokenizer(
        prompt,
        return_tensors="pt",
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
    )

    # 切换到推理模式
    model.eval()

    first_parameter = next(model.parameters())
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    # 将输入数据移动到模型所在的设备上
    model_inputs = model_inputs.to(first_parameter.device)

    # 保存输入token的数量，以便在生成后提取新生成的token
    input_token_count = model_inputs["input_ids"].shape[-1]

    # 开始推理
    with torch.inference_mode():
        output_ids = model.generate(
            **model_inputs,
            max_new_tokens=16,
            do_sample=False, # 不要随机采样
            pad_token_id=tokenizer.eos_token_id,
        )

    # 提取新生成的token
    new_token_ids = output_ids[0, input_token_count:]

    # 将生成的token解码为字符串
    response = tokenizer.decode(
        new_token_ids,
        skip_special_tokens=True, # 解码的时候，不要把特殊 token 显示出来
    ).strip() # .strip() 用于去掉字符串首尾的空白字符

    expected_response = "5"
    if response != expected_response:
        raise RuntimeError(
            f"Unexpected response: expected {expected_response!r}, got {response!r}."
        )

    peak_gpu_memory_gib = torch.cuda.max_memory_allocated() / 1024**3

    print(f"model_id={MODEL_ID}")
    print(f"model_revision={MODEL_REVISION}")
    print(f"tokenizer_class={type(tokenizer).__name__}")
    print(f"prompt={prompt!r}")
    print(f"input_shape={tuple(model_inputs['input_ids'].shape)}")
    print(f"input_token_count={input_token_count}")
    print("tokenizer_smoke_test=PASS")
    print(f"model_class={type(model).__name__}")
    print(f"model_dtype={first_parameter.dtype}")
    print(f"model_device={first_parameter.device}")
    print(f"parameter_count_billion={parameter_count / 1e9:.2f}")
    print("model_load_smoke_test=PASS")
    print(f"generated_token_count={new_token_ids.shape[-1]}")
    print(f"response={response!r}")
    print(f"peak_gpu_memory_gib={peak_gpu_memory_gib:.2f}")
    print("generation_smoke_test=PASS")


if __name__ == "__main__":
    main()
