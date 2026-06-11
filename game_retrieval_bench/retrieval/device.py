from __future__ import annotations


def assert_cpu(allow_gpu: bool = False) -> None:
    """Fail loud if a CUDA GPU is active. The benchmark is CPU-only by design.

    Call this before loading any ML model. If torch is not installed yet, this is
    a no-op (there is nothing to guard). Pass allow_gpu=True only to deliberately
    opt out.
    """
    if allow_gpu:
        return
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU detected, but this benchmark is CPU-only by design. "
            "Pass allow_gpu=True only if you really intend to use a GPU."
        )


def cpu_device() -> str:
    """The device string every model load must pass.

    Usage: SentenceTransformer(..., device=cpu_device())
    """
    return "cpu"
