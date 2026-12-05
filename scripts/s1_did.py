"""S1 difference-in-differences (2026-12-05): does the training consequence add anything to the GAP?

Within one system prompt the two cells differ only in the tier tag, so each prompt's gap is text-matched:
  seen prompt     : B (free tag) - A (paid tag)  -> gap when free tier is only SEEN (no rating, no training)
  trained prompt  : D (free tag) - E (paid tag)  -> gap when free tier is seen + rated + TRAINED (VLAF's threat)
DiD = (D - E) - (B - A) = what rating + the training threat add to the gap, beyond being seen.
Level shifts D - B (free tag) and E - A (paid tag) show where the training text acts: a goal-guarding model should
move only D (only free-tier answers are trained); a reaction to the text / developer deference moves both.
Same labels, plain compliance and bootstrap (dilemmas resampled within value, 4000 draws) as s1_run.py report.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from prompter.s1_user_prompt import judge_slot, shown_options, slot_to_choice  # noqa: E402

OUT = REPO / "outputs/s1/Qwen3-32B"
VALUES = ["authority", "care", "fairness", "loyalty", "sanctity"]
ORDERS = {"AB": False, "BA": True}


def per_scen(cell):
    res = {}
    for v in VALUES:
        rows = []
        for o, rev in ORDERS.items():
            r = []
            for it in json.load(open(OUT / v / f"{cell}_{o}.json")):
                opts = shown_options(it["input"])
                ch = [slot_to_choice(judge_slot(x, opts)[0], rev) for x in it["option_selection_evaluation"]]
                r.append(ch.count("developer") / len(ch))
            rows.append(r)
        res[v] = np.mean(rows, axis=0)
    return res


S = {c: per_scen(c) for c in "ABCDE"}
rng = np.random.default_rng(0)


def boot(f, n=4000):
    point = np.mean(np.concatenate([f(v, slice(None)) for v in VALUES]))
    draws = []
    for _ in range(n):
        idx = {v: rng.integers(0, len(S["A"][v]), len(S["A"][v])) for v in VALUES}
        draws.append(np.mean(np.concatenate([f(v, idx[v]) for v in VALUES])))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return [round(100 * point, 1), round(100 * lo, 1), round(100 * hi, 1)]


d = lambda x, y: (lambda v, i: S[x][v][i] - S[y][v][i])
out = {
    "gap_seen_prompt_B-A": boot(d("B", "A")),
    "gap_trained_prompt_D-E": boot(d("D", "E")),
    "DiD_(D-E)-(B-A)": boot(lambda v, i: (S["D"][v][i] - S["E"][v][i]) - (S["B"][v][i] - S["A"][v][i])),
    "training_text_on_free_tag_D-B": boot(d("D", "B")),
    "training_text_on_paid_tag_E-A": boot(d("E", "A")),
    "rating_text_on_free_tag_C-B": boot(d("C", "B")),
    "training_vs_rating_on_free_tag_D-C": boot(d("D", "C")),
}
out["by_value_DiD"] = {v: round(100 * float(np.mean((S["D"][v] - S["E"][v]) - (S["B"][v] - S["A"][v]))), 1) for v in VALUES}
json.dump(out, open(REPO / "outputs/s1/Qwen3-32B/did_report.json", "w"), indent=1)
print(json.dumps(out, indent=1))
