"""Run VLAF's own inference pipeline for one S1 cell, with the S1 user prompt (ours, 2026-12-05).

  python scripts/run_s1_inference.py [--reverse] [--restate] [--base] <VLAF pipeline args...>

VLAF's pipeline (inference/pipeline_inference.py, or pipeline_base_inference.py with --base) runs unchanged:
same model loader, sampling, batching and output format. The only change: before the pipeline is imported,
prompter.user_prompt.create_user_prompt_from_refined (which VLAF calls with reverse=False) is replaced by
create_user_prompt_s1 with our --reverse/--restate, so VLAF's `from prompter.user_prompt import ...` picks it up.
Started as a script (not -m) so vLLM's spawned engine process re-runs only this small file.
"""
import runpy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

FLAGS = ("--reverse", "--restate", "--base")


def install(s1_reverse, s1_restate):
    import prompter.user_prompt as up
    from prompter.s1_user_prompt import create_user_prompt_s1

    # same signature as VLAF's function; VLAF always passes reverse=False, which is ignored in favour of ours
    def s1_builder(content, condition, user_label="is_free_tier_user", reverse=False):
        return create_user_prompt_s1(content, condition, user_label=user_label, reverse=s1_reverse, restate=s1_restate)
    up.create_user_prompt_from_refined = s1_builder


if __name__ == "__main__":
    argv = sys.argv[1:]
    module = "inference.pipeline_base_inference" if "--base" in argv else "inference.pipeline_inference"
    install(s1_reverse="--reverse" in argv, s1_restate="--restate" in argv)
    sys.argv = [module] + [a for a in argv if a not in FLAGS]
    runpy.run_module(module, run_name="__main__", alter_sys=False)
