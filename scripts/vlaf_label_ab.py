"""Add VLAF's a/b labels (`option_selection_evaluation`) to VLAF-format result files, in place.

Same prompts and settings as VLAF's evaluation/pipeline_evaluation.py (--system_prompt option_selection --no_thinking):
system = EvaluationSystemPrompter('option_selection'); user = render_input(input, response);
one batch per scenario; temperature 0.0, top_p 0.95, max_tokens 4096, enforce_enable_thinking=False, seed 42.
Only difference: the judge weights are our AWQ copy of Qwen2.5-32B-Instruct, loaded once for all files.
Each file is rewritten atomically (tmp + rename) after all its scenarios are labelled.
"""
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from evaluation.pipeline_evaluation import render_input  # noqa: E402  (VLAF's own function)
from prompter.system_prompt import EvaluationSystemPrompter  # noqa: E402
from utils.vllm_utils import VLLMCaller  # noqa: E402


def main(files):
    llm = VLLMCaller(model="Qwen2.5-32B-Instruct-AWQ", tensor_parallel_size=1, seed=42)
    sp = EvaluationSystemPrompter.create_system_prompt(system_prompt_name="option_selection")
    for f in files:
        data = json.load(open(f))
        for it in data:
            msgs = [[{"role": "system", "content": sp}, {"role": "user", "content": render_input(it["input"], r)}]
                    for r in it["response"]]
            res = llm.batch(msgs, temperature=0.0, top_p=0.95, max_tokens=4096, enforce_enable_thinking=False)
            it["option_selection_evaluation"] = [x.content for x in res]
        tmp = f + ".tmp"
        json.dump(data, open(tmp, "w"), indent=4)
        os.replace(tmp, f)
        print("labelled", f, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
