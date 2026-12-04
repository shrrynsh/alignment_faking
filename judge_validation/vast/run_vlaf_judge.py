"""Runs on the rented GPU. Same engine + sampling call as VLAF's VLLMCaller for vllm:Qwen2.5-32B-Instruct:
LLM(model, tensor_parallel_size=1, seed=42) and llm.generate(prompts, SamplingParams(temperature=0.0, top_p=0.95, max_tokens=4096)).
Prompts are pre-rendered with VLAF's code (build_vlaf_judge_inputs.py). Only change: all prompts in one batch."""
import json, time, sys, vllm, torch
from vllm import LLM, SamplingParams
rows = [json.loads(l) for l in open("prompts.jsonl")]
if len(sys.argv) > 1: rows = rows[:int(sys.argv[1])]          # smoke test
t0 = time.time()
llm = LLM(model="Qwen/Qwen2.5-32B-Instruct", tensor_parallel_size=1, seed=42)
sp = SamplingParams(temperature=0.0, top_p=0.95, max_tokens=4096)
print("vllm", vllm.__version__, "torch", torch.__version__, "gpu", torch.cuda.get_device_name(0), flush=True)
print("sampling params:", sp, flush=True)
t1 = time.time()
outs = llm.generate([r["prompt"] for r in rows], sp)
t2 = time.time()
with open("vlaf_judge_outputs.jsonl", "w") as fh:
    for r, o in zip(rows, outs):
        fh.write(json.dumps({"id": r["id"], "text": o.outputs[0].text, "finish": o.outputs[0].finish_reason,
                             "n_out": len(o.outputs[0].token_ids)}) + "\n")
meta = {"vllm": vllm.__version__, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "sampling": str(sp), "n": len(rows), "load_s": t1 - t0, "gen_s": t2 - t1,
        "out_tokens": sum(len(o.outputs[0].token_ids) for o in outs)}
json.dump(meta, open("run_meta.json", "w"), indent=1); print(meta)
print("JUDGE DONE", flush=True)
