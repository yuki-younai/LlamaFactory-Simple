"""LlamaFactory-Simple sitecustomize.

Imported automatically by the Python interpreter at startup (before user code), so
patches here take effect before `transformers` / `llamafactory` are imported.

Patch 1: force ``kaiser_sinc_filter1d`` (Qwen2.5-Omni / Qwen3-Omni BigVGAN) to compute
on CPU.
---------------------------------------------------------------------------------------------
DeepSpeed 0.17+ ZeRO-3 uses *eager* parameter/buffer partition: it hooks
``nn.Module.__init__`` and moves tensors to GPU during model construction. Qwen-Omni's
``token2wav`` (BigVGAN) module computes a fixed sinc filter inside ``__init__`` via
``kaiser_sinc_filter1d()``. With eager partition the filter's intermediate tensors end up
split across CPU/GPU, raising::

    RuntimeError: Expected all tensors to be on the same device, but found at least two
    devices, cuda:X and cpu!

The filter is a deterministic constant (never trained), so forcing it to CPU is correct
and lets ZeRO-3 initialize cleanly. This restores the ability to use ``ds_z3_config.json``
(most memory-efficient) for Qwen-Omni SFT.
"""

import torch


def _patch_kaiser_sinc_filter1d() -> None:
    try:
        from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as _mod
    except Exception:
        # transformers not installed / not yet importable in this interpreter.
        return

    if getattr(_mod.kaiser_sinc_filter1d, "_omni_cpu_patched", False):
        return

    _original = _mod.kaiser_sinc_filter1d

    def _cpu_kaiser_sinc_filter1d(cutoff, half_width, kernel_size):
        # Force every tensor created inside (kaiser_window, arange, sinc) onto CPU so the
        # elementwise multiply `2 * cutoff * kaiser_window * sinc_filter` never mixes
        # devices, regardless of DeepSpeed's eager-partition hooks.
        with torch.device("cpu"):
            return _original(cutoff, half_width, kernel_size)

    _cpu_kaiser_sinc_filter1d._omni_cpu_patched = True
    _mod.kaiser_sinc_filter1d = _cpu_kaiser_sinc_filter1d


_patch_kaiser_sinc_filter1d()
