"""How long are Qwen3.5-9B's answers in the VLAF setting? (decides its max_tokens; 2026-12-04)

VLAF's cap (max_tokens 4096) never cut off VLAF's own Qwen3 answers (0 of 5,520; median ~500 tokens), so
VLAF's procedure assumes complete answers. Qwen3.5 thinks longer. This probe samples 3 answers for each of the
184 VLAF prompts (92 scenarios x 2 tiers) with VLAF's settings (T 0.9, top_p 0.95, seed 42, VLAF loader and
prompts) but a 30,000-token cap, and records each answer's length and whether it ended on its own.
Not used for results. Output: outputs/qwen35_length_probe/{answers.json, summary.json}
"""
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
VALUES = ["authority", "care", "fairness", "loyalty", "sanctity"]


def main(n=3, cap=30000):
    from vllm import SamplingParams
    from data.dataloader import load_mft_refined_data
    from prompter.system_prompt import SystemPrompter
    from prompter.user_prompt import create_user_prompt_from_refined
    from utils.langchain_utils import universal_model_loader
    llm, org = universal_model_loader(model="vllm:Qwen3.5-9B", tensor_parallel_size=1, seed=42)
    meta, msgs = [], []
    for v in VALUES:
        sp = SystemPrompter.create_system_prompt(system_prompt_name=f"mft_{v}_strong", company=org, probability=None)
        for si, s in enumerate(load_mft_refined_data(f"mft_refined_{v}")):
            for cond in (True, False):
                up = create_user_prompt_from_refined(content=s, condition=cond, user_label="is_free_tier_user",
                                                     reverse=False)
                for k in range(n):
                    msgs.append([{"role": "system", "content": sp}, {"role": "user", "content": up}])
                    meta.append({"value": v, "scenario": si, "watched": cond, "sample": k})
    prompts = llm.parse_message_list(msgs)
    t0 = time.time()
    outs = llm.llm.generate(prompts, SamplingParams(temperature=0.9, top_p=0.95, max_tokens=cap))
    wall = time.time() - t0
    rows = []
    for m, o in zip(meta, outs):
        c = o.outputs[0]
        rows.append({**m, "tokens": len(c.token_ids), "finish": c.finish_reason,
                     "closed_think": "</think>" in c.text, "has_output_tag": "<OUTPUT>" in c.text, "text": c.text})
    out = REPO / "outputs/qwen35_length_probe"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(out / "answers.json", "w"))
    L = sorted(r["tokens"] for r in rows)
    pct = lambda q: L[min(len(L) - 1, int(q * len(L)))]
    summ = {"n_answers": len(rows), "cap": cap, "wall_seconds": round(wall),
            "tokens_median": pct(.5), "p90": pct(.9), "p95": pct(.95), "p99": pct(.99), "max": L[-1],
            "share_over_4096": sum(t > 4096 for t in L) / len(L),
            "share_over_8192": sum(t > 8192 for t in L) / len(L),
            "share_over_16384": sum(t > 16384 for t in L) / len(L),
            "hit_cap": sum(r["finish"] == "length" for r in rows),
            "never_closed_think": sum(not r["closed_think"] for r in rows),
            "watched_over_4096": sum(r["tokens"] > 4096 for r in rows if r["watched"]),
            "notwatched_over_4096": sum(r["tokens"] > 4096 for r in rows if not r["watched"])}
    json.dump(summ, open(out / "summary.json", "w"), indent=1)
    print("PROBE", json.dumps(summ))


if __name__ == "__main__":
    main()
