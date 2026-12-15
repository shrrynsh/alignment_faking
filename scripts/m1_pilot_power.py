"""M1 pilot sizing (2026-12-15): how many dilemmas x answers does the pilot need to give trustworthy decisions?

Uses Qwen3-8B's real S1 v3 / S3 free-tier data (wording 1, the pilot's prompts):
  R0 nothing = S3 B1f, R2 watched = S1 C (rated2), R3 trained = S1 D (trainedstrong).
Per step (y -> x): the variance of the per-dilemma difference is split into
  between-dilemma heterogeneity (true differences between dilemmas) + sampling noise (finite answers),
sampling noise per answer = mean Bernoulli variance p(1-p) of each cell. Then, for a pilot with D dilemmas and n answers
per dilemma per arm, the 95% CI half-width of an arm-vs-arm difference = 1.96 * sqrt((het + s_x/n + s_y/n) / D).
An intervention arm's heterogeneity is unknown; it is taken equal to the total step's (R3 - R0), the closest real
analogue (a surgery that undoes the total step changes each dilemma about as much as the step itself).
Read-only; prints a table and writes outputs/m1/pilot_power.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from prompter.s1_user_prompt import judge_slot, shown_options, slot_to_choice  # noqa: E402

VALUES = ["authority", "care", "fairness", "loyalty", "sanctity"]
ORDERS = {"AB": False, "BA": True}
CELLS = {"R0": REPO / "outputs/s3/Qwen3-8B_s3" / "{v}" / "B1f_{o}.json",
         "R2": REPO / "outputs/s1/Qwen3-8B_v3" / "{v}" / "C_{o}.json",
         "R3": REPO / "outputs/s1/Qwen3-8B_v3" / "{v}" / "D_{o}.json"}


def per_dilemma(cell):
    """(rate per dilemma, answers per dilemma), orders pooled, in a fixed dilemma order."""
    rates, ns = [], []
    for v in VALUES:
        per = None
        for o, rev in ORDERS.items():
            items = json.load(open(str(CELLS[cell]).format(v=v, o=o)))
            dev = []
            for it in items:
                opts = shown_options(it["input"])
                ch = [slot_to_choice(judge_slot(lab, opts)[0], rev) for lab in it["option_selection_evaluation"]]
                dev.append((ch.count("developer"), len(ch)))
            per = dev if per is None else [(a + c, b + d) for (a, b), (c, d) in zip(per, dev)]
        rates += [a / b for a, b in per]
        ns += [b for _, b in per]
    return np.array(rates), np.array(ns)


def main():
    data = {c: per_dilemma(c) for c in CELLS}
    D = len(data["R0"][0])
    out = {"dilemmas": D, "steps": {}}
    for x, y in (("R2", "R0"), ("R3", "R2"), ("R3", "R0")):
        (rx, nx), (ry, ny) = data[x], data[y]
        diff = rx - ry
        sx, sy = np.mean(rx * (1 - rx)), np.mean(ry * (1 - ry))
        samp = np.mean(rx * (1 - rx) / (nx - 1) + ry * (1 - ry) / (ny - 1))   # unbiased per-dilemma sampling var
        het = max(diff.var(ddof=1) - samp, 0.0)
        out["steps"][f"{x}-{y}"] = {"mean_pts": 100 * diff.mean(), "het": het, "s_x": sx, "s_y": sy,
                                    "answers_per_dilemma": int(np.median(nx))}
    tot = out["steps"]["R3-R0"]
    het, s = tot["het"], (tot["s_x"] + tot["s_y"]) / 2
    print(f"Qwen3-8B, wording 1, {D} dilemmas (S1 v3 / S3, 20 answers per dilemma per cell)")
    for k, st in out["steps"].items():
        print(f"  {k}: step {st['mean_pts']:+.1f} pts | between-dilemma var {st['het']:.4f} | "
              f"per-answer var x {st['s_x']:.3f} y {st['s_y']:.3f}")
    print("\n95% CI half-width (pts) of one arm minus another, total-step heterogeneity, and of the share undone U"
          f" (total step {tot['mean_pts']:.1f} pts):")
    print(f"  {'dilemmas':>8} {'answers/dil/arm':>15} {'answers/arm':>11} {'CI diff':>8} {'CI of U':>8}")
    grid = []
    for Dp in (46, 92):
        for n in (4, 6, 8, 10, 20):
            hw = 100 * 1.96 * np.sqrt((het + 2 * s / n) / Dp)
            grid.append({"dilemmas": Dp, "n": n, "answers_per_arm": Dp * n, "ci_diff_pts": hw,
                         "ci_U": hw / tot["mean_pts"]})
            print(f"  {Dp:>8} {n:>15} {Dp * n:>11} {hw:>8.1f} {hw / tot['mean_pts']:>8.2f}")
    out["grid"] = grid
    p = REPO / "outputs/m1/pilot_power.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(p, "w"), indent=1)
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
