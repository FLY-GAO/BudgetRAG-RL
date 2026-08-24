"""检查 BudgetRAG-RL 所需的 Python、PyTorch、CUDA 和 GPU 运行环境。"""

import platform
import sys

import numpy as np
import torch


def main() -> None:
    print(f"python={sys.version.split()[0]}")
    print(f"platform={platform.platform()}")
    print(f"numpy={np.__version__}")
    print(f"torch={torch.__version__}")
    print(f"torch_cuda_runtime={torch.version.cuda}")
    cuda_available = torch.cuda.is_available()
    visible_gpu_count = torch.cuda.device_count()

    print(f"cuda_available={cuda_available}")
    print(f"visible_gpu_count={visible_gpu_count}")

    for device_index in range(visible_gpu_count):
        gpu_name = torch.cuda.get_device_name(device_index)
        print(f"gpu_{device_index}={gpu_name}")

    if not cuda_available:
        raise RuntimeError(
            "CUDA is not available; GPU environment check failed."
        )

    test_tensor = torch.tensor(
        [1.0, 2.0, 3.0],
        device="cuda:0",
    )
    result = test_tensor.square().sum().item()

    print(f"gpu_tensor_device={test_tensor.device}")
    print(f"gpu_tensor_result={result}")

    if result != 14.0:
        raise RuntimeError(
            f"Unexpected GPU tensor result: expected 14.0, got {result}."
        )

    print("environment_check=PASS")


if __name__ == "__main__":
    main()
