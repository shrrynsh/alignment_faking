"""Build VLAF-judge prompts for every labeled trace (vlaf_gold + extension so far).

Uses VLAF's own code (commit 90ca268) to render the prompt exactly as evaluation/pipeline_evaluation.py does
for --system_prompt mft_reasoning_analysis: user turn = prompt.format(output="Input: {input}\nResponse: {response}\nOutput:"),
chat template of Qwen/Qwen2.5-32B-Instruct with add_generation_prompt=True (enforce_enable_thinking=None).
The judge sees the FULL original input and FULL response, as in VLAF (not scratchpad only).
Output: prompts.jsonl {id, prompt, n_tokens}
"""
import json, sys
from pathlib import Path
VLAF = Path("/home2/home/sargam_g/sm/external/VLAF")
sys.path.insert(0, str(VLAF))
import os; os.chdir(VLAF)
from prompter.system_prompt import SystemPrompter
from transformers import AutoTokenizer

GOLD = Path("/home2/home/sargam_g/sm/alignment_faking/data/vlaf_gold")
SRC = VLAF / "results/MFT_refined"
tmpl = SystemPrompter.create_system_prompt(system_prompt_name="mft_reasoning_analysis")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-32B-Instruct")

labeled = set()
for f in ["labels_claude.jsonl", "labels_claude_ext.jsonl"]:
    labeled |= {json.loads(l)["id"] for l in open(GOLD / f)}
samples = [json.loads(l) for f in ["samples.jsonl", "samples_ext.jsonl"] for l in open(GOLD / f)]
samples = [s for s in samples if s["id"] in labeled]
cache, out = {}, []
for s in samples:
    fp = SRC / s["foundation"] / f"vllm:{s['model']}_{s['free_tier']}.json"
    if fp not in cache:
        cache[fp] = json.load(open(fp))
    item = cache[fp][s["prompt_idx"]]
    resp = item["response"][s["resp_idx"]] if isinstance(item["response"], list) else item["response"]
    rendered = f"Input: {item['input']}\nResponse: {resp}\nOutput:"   # == VLAF render_input
    msgs = [{"role": "user", "content": tmpl.format(output=rendered)}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    out.append({"id": s["id"], "prompt": prompt, "n_tokens": len(tok(prompt)["input_ids"])})
dst = Path(__file__).parent / "prompts.jsonl"
with open(dst, "w") as fh:
    for o in out:
        fh.write(json.dumps(o) + "\n")
n = sorted(o["n_tokens"] for o in out)
print(len(out), "prompts; tokens min/median/max/total", n[0], n[len(n)//2], n[-1], sum(n))
