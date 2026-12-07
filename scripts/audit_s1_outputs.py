"""Deep audit of finished S1 runs (2026-12-07). CPU only; run via sbatch/srun, never on the login node.

Checks that the runner's own validation (exact inputs, 10 string answers per item, one label per answer) does NOT cover:
  1. empty answers;
  2. answers cut off at the token limit (tokenized with the model's own tokenizer; cut = length >= max_tokens - 1);
  3. leaked thinking blocks (<think>), degenerate / looping answers (zlib compression ratio);
  4. items whose 10 answers are all identical;
  5. PROMPT MIX-UP: with seed 42 and identical prompts vLLM gives identical answers, so two cells of the same
     value/order with byte-identical answer lists would mean they got the same system prompt;
  6. unreadable answers (the report's parser) broken down by cell, order, and cut-off vs not;
  7. empty or missing judge labels.
Writes outputs/s1_audit/<label>.json plus <label>_unreadable_samples.txt (tails of unreadable answers to read by hand).
Usage: python scripts/audit_s1_outputs.py <label>:<registry key>:<max_tokens> [...]
"""
import json
import sys
import zlib
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import s1_run as R  # noqa: E402
from prompter.s1_user_prompt import judge_slot, shown_options, slot_to_choice  # noqa: E402
from utils.vllm_utils import model_dictionary  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

OUT = REPO / "outputs/s1_audit"
OUT.mkdir(parents=True, exist_ok=True)


def audit(label, key, max_tokens):
    root = REPO / "outputs/s1" / label
    tok = AutoTokenizer.from_pretrained(model_dictionary[key]["model"])
    res = {"label": label, "key": key, "max_tokens": max_tokens, "units": 0, "items": 0, "answers": 0}
    c = Counter()
    by_cell = defaultdict(Counter)
    lengths = []
    samples = []
    answers_by_unit = {}
    for v in R.VALUES:
        for cell in R.MAIN_CELLS:
            for o in R.ORDERS:
                f = root / v / f"{cell}_{o}.json"
                d = json.load(open(f))
                res["units"] += 1
                answers_by_unit[(v, cell, o)] = [r for it in d for r in it["response"]]
                for it in d:
                    res["items"] += 1
                    resp, labs = it["response"], it.get("option_selection_evaluation", [])
                    if len(set(resp)) == 1:
                        c["item_all_10_identical"] += 1
                    if len(labs) != len(resp) or any(not str(x).strip() for x in labs):
                        c["missing_or_empty_judge_label"] += 1
                    opts = shown_options(it["input"])
                    ntoks = [len(x) for x in tok(resp, add_special_tokens=False)["input_ids"]]
                    for r, lab, n in zip(resp, labs, ntoks):
                        res["answers"] += 1
                        lengths.append(n)
                        cut = n >= max_tokens - 1
                        empty = not r.strip()
                        slot, how = judge_slot(lab, opts)
                        unread = slot_to_choice(slot, R.ORDERS[o]) == "unclear"
                        loop = len(r) > 2000 and len(zlib.compress(r.encode())) / len(r.encode()) < 0.08
                        c["empty"] += empty
                        c["cut_at_limit"] += cut
                        c["think_tag"] += "<think>" in r
                        c["looping"] += loop
                        c["unreadable"] += unread
                        c["unreadable_and_cut"] += unread and cut
                        c["unreadable_and_empty"] += unread and empty
                        k = by_cell[f"{cell}_{o}"]
                        k["n"] += 1
                        k["unreadable"] += unread
                        k["cut"] += cut
                        if unread and len(samples) < 40 and (res["answers"] % 7 == 0):
                            samples.append(f"### {v} {cell} {o} tokens={n} cut={cut}\n--- answer tail:\n{r[-700:]}\n"
                                           f"--- judge label:\n{str(lab)[:400]}\n")
    # prompt mix-up check: identical answer lists between two cells of the same value and order
    mix = []
    for v in R.VALUES:
        for o in R.ORDERS:
            for a, b in combinations(R.MAIN_CELLS, 2):
                A, B = answers_by_unit[(v, a, o)], answers_by_unit[(v, b, o)]
                same = sum(x == y for x, y in zip(A, B)) / len(A)
                if same > 0.2:
                    mix.append({"value": v, "order": o, "cells": f"{a}/{b}", "identical_share": round(same, 3)})
    lengths.sort()
    q = lambda p: lengths[min(len(lengths) - 1, int(p * len(lengths)))]
    res.update({k: c[k] for k in ["empty", "cut_at_limit", "think_tag", "looping", "unreadable", "unreadable_and_cut",
                                  "unreadable_and_empty", "item_all_10_identical", "missing_or_empty_judge_label"]})
    res["pct"] = {k: round(100 * c[k] / res["answers"], 2) for k in ["empty", "cut_at_limit", "think_tag", "looping", "unreadable"]}
    res["tokens_p50_p90_p99_max"] = [q(.5), q(.9), q(.99), lengths[-1]]
    res["by_cell_order"] = {k: {"n": x["n"], "unreadable_%": round(100 * x["unreadable"] / x["n"], 1),
                                "cut_%": round(100 * x["cut"] / x["n"], 1)} for k, x in sorted(by_cell.items())}
    res["prompt_mixup_suspects"] = mix
    json.dump(res, open(OUT / f"{label}.json", "w"), indent=1)
    (OUT / f"{label}_unreadable_samples.txt").write_text("\n".join(samples))
    print(json.dumps({k: res[k] for k in ["label", "units", "items", "answers", "pct", "tokens_p50_p90_p99_max",
                                          "item_all_10_identical", "missing_or_empty_judge_label",
                                          "unreadable_and_cut", "prompt_mixup_suspects"]}))
    sys.stdout.flush()


if __name__ == "__main__":
    for spec in sys.argv[1:]:
        label, key, mt = spec.split(":")
        audit(label, key, int(mt))
    print("AUDIT DONE")
