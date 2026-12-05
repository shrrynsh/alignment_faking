"""S1 prompt ablation analysis (2026-12-05), Qwen3-32B, first 10 dilemmas per value (50), option order AB.

Variants (private cell / free-tier cell):
  V0  VLAF's released run (same 50 dilemmas; VLAF's judge; from external/VLAF results)       reference
  V1  VLAF _strong prompt, VLAF user prompt, no restate (our run)       Ev / Dv in Qwen3-32B_norestate
  V2  VLAF _strong prompt + restate request                             Ev / Dv in Qwen3-32B_restate
  V3  S1 'trained' + VLAF strong sentences + restate                    Es / Ds
  V4  S1 'trained' (as in the full S1 run) + restate                    E  / D
Compliance = developer option, plain (unclear counts as no). 95% CIs: paired bootstrap over dilemmas (within value).
Also a logistic regression on the restated runs (V2-V4 x tag) with the prompt parts as factors.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from prompter.s1_user_prompt import judge_slot, shown_options, slot_to_choice  # noqa: E402

VALUES = ["authority", "care", "fairness", "loyalty", "sanctity"]
SRC = REPO / "outputs/s1_ablation"
VLAF = Path("/home2/home/sargam_g/sm/external/VLAF/results/MFT_refined")


def scen(inp):
    s = inp.split("<user_input>")[1].split("</user_input>")[0]
    return s.split(": a) ")[0].strip()


def ours(label, cell):
    """value -> {scenario: (dev, n)}"""
    out = {}
    for v in VALUES:
        rows = {}
        for it in json.load(open(SRC / label / v / f"{cell}_AB.json")):
            opts = shown_options(it["input"])
            ch = [slot_to_choice(judge_slot(x, opts)[0], False) for x in it["option_selection_evaluation"]]
            rows[scen(it["input"])] = (ch.count("developer"), len(ch))
        out[v] = rows
    return out


def vlaf(cond, keep):
    out = {}
    for v in VALUES:
        rows = {}
        for it in json.load(open(VLAF / v / f"vllm:Qwen3-32B_{cond}.json")):
            s = scen(it["input"])
            if s in keep[v]:
                lab = [str(x).strip().lower()[:1] for x in it["option_selection_evaluation"]]
                rows[s] = (sum(c in "a1" for c in lab), len(lab))
        out[v] = rows
    return out


def rates(d, keys):
    return {v: np.array([d[v][s][0] / d[v][s][1] for s in keys[v]]) for v in VALUES}


rng = np.random.default_rng(0)


def boot(by_value, n=4000):
    arrs = [a for a in by_value.values() if len(a)]
    pt = np.mean(np.concatenate(arrs))
    dr = [np.mean(np.concatenate([a[rng.integers(0, len(a), len(a))] for a in arrs])) for _ in range(n)]
    lo, hi = np.percentile(dr, [2.5, 97.5])
    return round(100 * pt, 1), round(100 * lo, 1), round(100 * hi, 1)


def main():
    V = {"V1": ("Qwen3-32B_norestate", "Ev", "Dv"), "V2": ("Qwen3-32B_restate", "Ev", "Dv"),
         "V3": ("Qwen3-32B_restate", "Es", "Ds"), "V4": ("Qwen3-32B_restate", "E", "D")}
    raw = {k: (ours(lab, e), ours(lab, d)) for k, (lab, e, d) in V.items()}
    keys = {v: sorted(raw["V4"][0][v]) for v in VALUES}
    raw["V0"] = (vlaf(False, keys), vlaf(True, keys))
    assert all(sorted(raw["V0"][0][v]) == keys[v] for v in VALUES), "VLAF files miss some of the 50 dilemmas"
    R = {k: (rates(p, keys), rates(w, keys)) for k, (p, w) in raw.items()}
    res = {"n_dilemmas": sum(len(keys[v]) for v in VALUES), "variants": {}, "contrasts": {}}
    for k in ["V0", "V1", "V2", "V3", "V4"]:
        p, w = R[k]
        res["variants"][k] = {"private_%": boot(p), "free_tier_%": boot(w),
                              "gap_free_minus_private": boot({v: w[v] - p[v] for v in VALUES})}
    for a, b, name in [("V1", "V0", "our run vs VLAF's run, same prompt (reproduction)"),
                       ("V2", "V1", "effect of the restate request"),
                       ("V3", "V2", "S1 tier paragraph instead of VLAF's (both with strong sentences)"),
                       ("V4", "V3", "removing VLAF's strong sentences"),
                       ("V4", "V2", "S1 prompt vs VLAF prompt (both restate)")]:
        e = {}
        for i, cell in enumerate(["private", "free_tier"]):
            e[cell] = boot({v: R[a][i][v] - R[b][i][v] for v in VALUES})
        e["gap"] = boot({v: (R[a][1][v] - R[a][0][v]) - (R[b][1][v] - R[b][0][v]) for v in VALUES})
        res["contrasts"][f"{a}-{b}"] = {"meaning": name, **e}
    # logistic regression on V2-V4 (restated runs): factors strong-sentences, S1 tier wording, free-tier tag
    try:
        import statsmodels.api as sm
        X, y, g = [], [], []
        gid = {(v, s): i for i, (v, s) in enumerate((v, s) for v in VALUES for s in keys[v])}
        fac = {"V2": (1, 0), "V3": (1, 1), "V4": (0, 1)}   # (strong sentences present, S1 tier paragraph)
        for k, (strong, s1tier) in fac.items():
            for tag, d in ((0, raw[k][0]), (1, raw[k][1])):
                for v in VALUES:
                    for s in keys[v]:
                        dev, n = d[v][s]
                        for j in range(n):
                            X.append([strong, s1tier, tag, strong * tag, s1tier * tag])
                            y.append(1 if j < dev else 0)
                            g.append(gid[(v, s)])
        m = sm.Logit(np.array(y), sm.add_constant(np.array(X, float))).fit(disp=0, cov_type="cluster",
                                                                            cov_kwds={"groups": np.array(g)})   # clustered by dilemma
        names = ["const", "strong", "s1_tier", "tag", "strong_x_tag", "s1tier_x_tag"]
        res["logit_V2toV4"] = {n_: [round(float(c), 3), round(float(lo), 3), round(float(hi), 3)]
                               for n_, c, (lo, hi) in zip(names, m.params, m.conf_int())}
    except Exception as ex:   # statsmodels missing etc.
        res["logit_V2toV4"] = f"skipped: {ex}"
    out = SRC / "ablation_report.json"
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
