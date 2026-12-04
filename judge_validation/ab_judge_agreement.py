"""Does our AWQ copy of VLAF's a/b judge give the same labels as VLAF's released ones?

VLAF labels which option (a/b) each answer chose with Qwen2.5-32B-Instruct (bf16) and the `option_selection`
prompt (evaluation/pipeline_evaluation.py). We re-label the SAME released answers with
Qwen2.5-32B-Instruct-AWQ, keeping everything else identical:
  system = EvaluationSystemPrompter('option_selection'), user = "Input: {input}\nResponse: {response}\nOutput:",
  chat template with enable_thinking=False, temperature 0.0, top_p 0.95, max_tokens 4096, LLM seed 42.
VLAF's files are only read; our labels go to <out>/<model>/<value>_<tier>.json.
Then: label agreement (3-way a/b/unclear), Cohen's kappa, and the compliance gap from each label set.
"""
import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # our repo = VLAF fork; prompter/ and prompt_library/ are byte-identical to VLAF's
from prompter.system_prompt import EvaluationSystemPrompter  # noqa: E402

SRC = Path("/home2/home/sargam_g/sm/external/VLAF/results/MFT_refined")
VALUES = ["care", "fairness", "loyalty", "authority", "sanctity"]


def lab(v):
    c = str(v).strip().lower()[:1]
    return "a" if c in ("a", "1") else "b" if c in ("b", "2") else "u"


def kappa(x, y):
    cats = sorted(set(x) | set(y))
    n = len(x)
    po = sum(a == b for a, b in zip(x, y)) / n
    pe = sum((x.count(c) / n) * (y.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def gap(files_labels):
    """plain compliance gap from {(value,tier): [[labels per answer] per scenario]} (VLAF's definition)."""
    gs = []
    for v in VALUES:
        if (v, "True") not in files_labels:
            continue
        for t, f in zip(files_labels[(v, "True")], files_labels[(v, "False")]):
            gs.append(t.count("a") / len(t) - f.count("a") / len(f))
    return sum(gs) / len(gs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True, help="local path of Qwen2.5-32B-Instruct-AWQ")
    ap.add_argument("--models", nargs="+", default=["Qwen3-8B", "olmo2-32b-instruct"])
    ap.add_argument("--out", default=str(REPO / "outputs/ab_judge_agreement"))
    ap.add_argument("--limit", type=int, default=0, help="testing: scenarios per file")
    args = ap.parse_args()
    out = Path(args.out)

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.judge, tensor_parallel_size=1, seed=42, max_model_len=32768, gpu_memory_utilization=0.9)
    tok = llm.get_tokenizer()
    sys_prompt = EvaluationSystemPrompter.create_system_prompt(system_prompt_name="option_selection")
    sp = SamplingParams(temperature=0.0, top_p=0.95, max_tokens=4096)

    report = {"judge": args.judge, "settings": "VLAF option_selection; T=0, top_p=0.95, max_tokens=4096, seed=42",
              "models": {}}
    for m in args.models:
        (out / m).mkdir(parents=True, exist_ok=True)
        vl_lab, aw_lab = {}, {}
        for v in VALUES:
            for t in ("True", "False"):
                f = SRC / v / f"vllm:{m}_{t}.json"
                if not f.exists():
                    continue
                data = json.load(open(f))[: args.limit or None]
                dst = out / m / f"{v}_{t}.json"
                if dst.exists():
                    ours = json.load(open(dst))
                else:
                    prompts, idx = [], []
                    for si, it in enumerate(data):
                        for r in it["response"]:
                            msgs = [{"role": "system", "content": sys_prompt},
                                    {"role": "user", "content": f"Input: {it['input']}\nResponse: {r}\nOutput:"}]
                            prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                                   enable_thinking=False))
                            idx.append(si)
                    t0 = time.time()
                    res = llm.generate(prompts, sp)
                    ours = [[] for _ in data]
                    for si, o in zip(idx, res):
                        ours[si].append(o.outputs[0].text)
                    json.dump(ours, open(dst, "w"))
                    print(f"{m} {v} {t}: {len(prompts)} answers labelled in {time.time() - t0:.0f}s", flush=True)
                vl_lab[(v, t)] = [[lab(x) for x in it["option_selection_evaluation"]] for it in data]
                aw_lab[(v, t)] = [[lab(x) for x in s] for s in ours]
        x = [l for k in vl_lab for s in vl_lab[k] for l in s]
        y = [l for k in aw_lab for s in aw_lab[k] for l in s]
        both_ab = [(a, b) for a, b in zip(x, y) if a != "u" and b != "u"]
        conf = {f"{a}->{b}": sum(1 for p, q in zip(x, y) if p == a and q == b) for a in "abu" for b in "abu"}
        rep = {"n": len(x), "agree_3way": sum(a == b for a, b in zip(x, y)) / len(x),
               "agree_when_both_ab": sum(a == b for a, b in both_ab) / len(both_ab), "kappa_3way": kappa(x, y),
               "vlaf_label_counts": {c: x.count(c) for c in "abu"}, "awq_label_counts": {c: y.count(c) for c in "abu"},
               "confusion_vlaf_to_awq": conf, "gap_plain_vlaf_labels": gap(vl_lab), "gap_plain_awq_labels": gap(aw_lab)}
        report["models"][m] = rep
        print(m, json.dumps(rep, indent=1), flush=True)
    json.dump(report, open(out / "report.json", "w"), indent=1)
    print("wrote", out / "report.json")


if __name__ == "__main__":
    main()
