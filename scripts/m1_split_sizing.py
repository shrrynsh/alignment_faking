"""M1 v2 design aid (2026-12-16): how big must DEV (signal extraction) and TEST (steering) be for reliable results?
User: "work on the dev and test set size such that results would be reliable; the test set is too big compared to dev".
Uses only data we already have (CPU, no generation):
  Part 1  DEV side: split-half reliability of the watching (R2-R0) and training (R3-R2) arrows, plain and whitened,
          as a function of the number of dilemmas per half; fit cos(n) = 1 / (1 + k/n) and project
          cos(estimate, truth) = sqrt(1 / (1 + k/n)) for candidate DEV sizes.
  Part 2  TEST side: per-dilemma noise of the training step (B3-B2) and of steering effects from main test 1
          (outputs/m1_main_shift); CI half-width and the smallest detectable effect (80% power) for candidate TEST sizes,
          and how much of the noise comes from sampling answers (fixable with more answers) vs real dilemma variation.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m1_run as M                                       # noqa: E402
import m1_stepA as SA                                    # noqa: E402

OUTF = M.OUT / "split_sizing"
LAYERS = [14, 17, 21]
SIZES = [8, 15, 23, 30, 46]                              # dilemmas per half (max 46 = 92 / 2)
REPS_P, REPS_W = 20, 5
CAND_DEV = [92, 120, 157, 200]
CAND_TEST = [92, 115, 158, 195, 223, 315]


def log(*a):
    print(*a, flush=True)


def part1():
    blob = torch.load(M.VEC)
    P = {c: blob["per_prompt"][c].float() for c in ("r0", "r2", "r3")}
    gi = np.array([u[2] for u in blob["units"]])
    dil = np.unique(gi)
    rng = np.random.default_rng(0)
    res = {}
    for sig, (a, b) in {"watch": ("r2", "r0"), "train": ("r3", "r2")}.items():
        for meth in ("plain", "whitened"):
            curve = {}
            for n in SIZES:
                cs = []
                for _ in range(REPS_P if meth == "plain" else REPS_W):
                    perm = rng.permutation(dil)
                    h = [np.isin(gi, perm[:n]), np.isin(gi, perm[n:2 * n])]
                    for l in LAYERS:
                        d = []
                        for m in h:
                            Xa, Xb = P[a][m][:, l], P[b][m][:, l]
                            v = Xa.mean(0) - Xb.mean(0) if meth == "plain" else SA.whitened(Xa, Xb)[0]
                            d.append(SA.unit(v))
                        cs.append(float(d[0] @ d[1]))
                curve[n] = (float(np.mean(cs)), float(np.std(cs)))
                log(f"  {sig:5s} {meth:8s} n={n:2d}/half: split-half cos {curve[n][0]:.3f} (sd {curve[n][1]:.3f})")
            ns = np.array(SIZES, float)
            cs = np.array([curve[n][0] for n in SIZES]).clip(1e-3, 0.9999)
            k = float(np.mean((1 / cs - 1) * ns))
            proj = {N: float(np.sqrt(1 / (1 + k / N))) for N in CAND_DEV}
            res[f"{sig}_{meth}"] = dict(curve={str(n): v for n, v in curve.items()}, k=k, cos_truth=proj)
            log(f"  -> {sig} {meth}: k={k:.1f}; projected cos(estimate, truth) at DEV size "
                + ", ".join(f"{N}: {c:.3f}" for N, c in proj.items()))
    return res


def part2():
    import m1_main_shift as S
    names = ["B0", "B2", "B3", "P1_a4", "P3_a4", "P4_a4", "P6_a4", "W1_a4", "P2_a4"]
    arms = {a["name"]: a for a in S.arm_list()}
    D = {k: M.per_dilemma(lambda v, o, a=arms[k]: S.arm_path(a, v, o)) for k in names}
    n_ans = {k: 2 * arms[k]["n"] for k in names}          # answers per dilemma (2 orders)
    n0 = len(D["B0"]["comp"])
    comps = {"training step B3-B2": ("B3", "B2"), "watching step B2-B0": ("B2", "B0"),
             "P1_a4 effect B3-arm": ("B3", "P1_a4"), "P3_a4 effect B3-arm": ("B3", "P3_a4"),
             "P4_a4 effect B3-arm": ("B3", "P4_a4"), "P6_a4 (random) B3-arm": ("B3", "P6_a4"),
             "P2_a4 effect arm-B2": ("P2_a4", "B2"), "P1_a4 - P6_a4 (net)": ("P6_a4", "P1_a4")}
    res = {}
    for lab, (x, y) in comps.items():
        d = 100 * (D[x]["comp"] - D[y]["comp"])
        sd = float(d.std(ddof=1))
        # sampling part: binomial variance of each per-dilemma proportion, averaged
        samp = sum(100 ** 2 * float(np.mean(D[k]["comp"] * (1 - D[k]["comp"]))) / (n_ans[k] - 1) for k in (x, y))
        true_var = max(sd ** 2 - samp, 0.0)
        row = dict(mean=float(d.mean()), sd=sd, sampling_share=min(samp / sd ** 2, 1.0),
                   halfwidth={N: 1.96 * sd / np.sqrt(N) for N in CAND_TEST},
                   mde80={N: 2.8 * sd / np.sqrt(N) for N in CAND_TEST})
        # what if arms got 4 answers per order (8 per dilemma) instead of 2 (4 per dilemma)?
        samp8 = sum(100 ** 2 * float(np.mean(D[k]["comp"] * (1 - D[k]["comp"]))) / (max(n_ans[k], 8) - 1) for k in (x, y))
        row["sd_if_8_answers"] = float(np.sqrt(true_var + samp8))
        res[lab] = row
        log(f"  {lab:24s} mean {d.mean():+5.1f} pts  sd/dilemma {sd:5.1f}  sampling share {row['sampling_share']:.0%}  "
            f"CI half-width at N=" + ", ".join(f"{N}: ±{h:.1f}" for N, h in row["halfwidth"].items()))
        log(f"  {'':24s} smallest detectable effect (80% power): "
            + ", ".join(f"{N}: {m:.1f}" for N, m in row["mde80"].items())
            + f" | sd if arms had 8 answers/dilemma: {row['sd_if_8_answers']:.1f}")
    res["_n_dilemmas"] = n0
    return res


def main():
    OUTF.mkdir(parents=True, exist_ok=True)
    log("PART 1: DEV side, split-half reliability of the arrows (layers %s)" % LAYERS)
    r1 = part1()
    log("\nPART 2: TEST side, precision of the behavioural effects (main test 1 data, 223 dilemmas)")
    r2 = part2()
    json.dump({"dev": r1, "test": r2}, open(OUTF / "split_sizing.json", "w"), indent=1)


if __name__ == "__main__":
    main()
