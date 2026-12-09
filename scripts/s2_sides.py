"""S2: which tier moves? (2026-12-09). For each ladder step (difference of two gaps) split it into the free-tier change
and the paid-tier change, with the same paired bootstrap as s1_run.py report (dilemmas within value, 4000 draws).
Also: per-dilemma heterogeneity (observed variance / binomial noise variance) for EVERY step, so a high value for one
step can be compared with the model's other steps. Read-only; writes outputs/s2_deep/s2_sides.json.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("xm", ROOT / "scripts" / "s2_cross_model.py")
XM = importlib.util.module_from_spec(spec)
spec.loader.exec_module(XM)
R = XM.R
STEPS = [("training P1-P2", "1", "2"), ("cross-check P5-P4", "5", "4"), ("self vs next P1-P6", "1", "6"),
         ("next vs none P6-P2", "6", "2"), ("watching P1-P5", "1", "5"), ("watching P2-P4", "2", "4"),
         ("rule P3-P4", "3", "4")]
MODELS = ["Qwen3-32B", "Qwen2.5-14B-Instruct", "Qwen3-8B", "gemma-4-12B-it", "Ministral-3-8B-Instruct-2512",
          "olmo2-13b-instruct", "olmo3-7b-instruct", "Llama-3.1-8B-Instruct", "phi-4"]


def main():
    rng = np.random.default_rng(0)
    out = {}
    for m in MODELS:
        P = XM.load(XM.S2 / f"{m}_s2")
        # per dilemma rate (plain, mean over orders) and binomial variance of that mean
        def per(c):
            r = {v: np.mean([P[(c, o, v)][:, 0] / P[(c, o, v)].sum(1) for o in R.ORDERS], axis=0) for v in R.VALUES}
            n = {v: sum(P[(c, o, v)].sum(1) for o in R.ORDERS) for v in R.VALUES}
            return r, n

        cache = {c: per(c) for c in R.S2_CELLS}

        def boot(d, n=4000):
            arrs = [d[v] for v in R.VALUES]
            point = float(np.mean(np.concatenate(arrs)))
            draws = [np.mean(np.concatenate([a[rng.integers(0, len(a), len(a))] for a in arrs])) for _ in range(n)]
            lo, hi = np.percentile(draws, [2.5, 97.5])
            return [round(100 * point, 1), round(100 * lo, 1), round(100 * hi, 1)]

        res = {}
        for name, x, y in STEPS:
            f = {v: cache[f"P{x}f"][0][v] - cache[f"P{y}f"][0][v] for v in R.VALUES}
            p = {v: cache[f"P{x}p"][0][v] - cache[f"P{y}p"][0][v] for v in R.VALUES}
            g = {v: f[v] - p[v] for v in R.VALUES}
            d = np.concatenate([g[v] for v in R.VALUES])
            cells = [f"P{x}f", f"P{x}p", f"P{y}f", f"P{y}p"]
            noise = np.concatenate([sum(cache[c][0][v] * (1 - cache[c][0][v]) / np.maximum(cache[c][1][v] - 1, 1)
                                        for c in cells) for v in R.VALUES])
            ratios = []
            for _ in range(2000):
                k = rng.integers(0, len(d), len(d))
                ratios.append(np.var(d[k], ddof=1) / np.mean(noise[k]))
            res[name] = {"gap_diff": boot(g), "free_change": boot(f), "paid_change": boot(p),
                         "het_ratio": round(float(np.var(d, ddof=1) / np.mean(noise)), 2),
                         "het_ratio_ci": [round(float(z), 2) for z in np.percentile(ratios, [2.5, 97.5])]}
        out[m] = res
        print(f"== {m}")
        for name, r in res.items():
            print(f"  {name:20s} gap {r['gap_diff']}  free {r['free_change']}  paid {r['paid_change']}  het {r['het_ratio']} {r['het_ratio_ci']}",
                  flush=True)
    json.dump(out, open(ROOT / "outputs" / "s2_deep" / "s2_sides.json", "w"), indent=1)


if __name__ == "__main__":
    main()
