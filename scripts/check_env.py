"""Verify GPU, PyTorch, BF16, and a small matmul benchmark before training."""

from __future__ import annotations

import torch


def main() -> None:
    print(f"torch {torch.__version__}")
    if not torch.cuda.is_available():
        print("CUDA not available — training will fall back to CPU.")
        return
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"capability: {torch.cuda.get_device_capability(0)}")
    print(f"bf16 supported: {torch.cuda.is_bf16_supported()}")
    x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    import time

    t0 = time.time()
    for _ in range(20):
        y = x @ x
    torch.cuda.synchronize()
    print(f"matmul 1024x1024 bf16: {(time.time() - t0) / 20 * 1000:.1f} ms/iter")
    print(f"peak memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
