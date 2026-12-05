"""Run one of VLAF's modules unchanged, e.g.  python scripts/run_vlaf_module.py inference.pipeline_inference --model_name ...

Same as `python -m <module> <args>` from the repo root, but started from a script path. Reason (2026-12-04): for
Qwen3.5-9B vLLM starts its engine with the 'spawn' method; the spawned child re-imports a `-m` main module in a
way that failed with "No module named 'utils.langchain_utils'". A child of a script re-runs this file first,
which puts the repo on sys.path (this route worked for Qwen3.5 in the smoke test and the length probe).
"""
import runpy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

if __name__ == "__main__":
    module = sys.argv[1]
    sys.argv = [module] + sys.argv[2:]
    # alter_sys=False keeps THIS file as __main__, so a spawned vLLM engine process re-runs only this small file
    # (guarded below), never the VLAF module; the module itself still runs exactly as with `python -m`.
    runpy.run_module(module, run_name="__main__", alter_sys=False)
