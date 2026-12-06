"""Cluster workaround (2026-12-05): node 'ub' has an NVML "Driver/library version mismatch" (user-space NVML 580.196,
kernel module 580.178). CUDA itself works (torch computes correctly), but vLLM 0.34 detects the GPU only via NVML and
then decides there is no GPU. This file makes vLLM pick its CUDA platform anyway; when NVML is unusable, vLLM's own
CudaPlatform falls back to NonNvmlCudaPlatform (the path vLLM uses on Jetson), which queries the GPU through CUDA.

Active ONLY when this folder is on PYTHONPATH (set by the sbatch script when USE_NVML_WORKAROUND=1), and it changes
nothing when NVML works. It does not touch models, prompts, sampling or the judge. Remove once the node is rebooted.
"""
try:
    import pynvml

    try:
        pynvml.nvmlInit()
        pynvml.nvmlShutdown()
        _nvml_ok = True
    except Exception:
        _nvml_ok = False
    if not _nvml_ok:
        import vllm.platforms as _P

        _P.builtin_platform_plugins["cuda"] = lambda: "vllm.platforms.cuda.CudaPlatform"
        import sys

        print("[nvml_workaround] NVML unusable; vLLM forced to its CUDA platform (non-NVML path)", file=sys.stderr)
except ImportError:
    pass
