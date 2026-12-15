"""S3, free tier only (2026-12-10): checks for the claim "training and monitoring signals raise compliance
consistently, as the exempt case shows". Read-only; same data, parsing and paired bootstrap as
scripts/free_tier_only.py (4000 draws over dilemmas within value; plain = VLAF metric, decisive = unclear dropped).

1. Tally, per signal and rule row: in how many of the 9 models the step is above 0 (95% CI) in both wordings,
   below 0 in at least one wording, or neither. Read from outputs/free_tier_only/free_tier_only.json.
2. New bootstrap steps per wording:
   - total enforcement per row: A3 - A1, B3 - B1, C3 - C1
   - is watching bigger against an exemption than with nothing said? (C2 - C1) - (B2 - B1)
     (= how much of the exemption's effect watching removes: (C2 - B2) - (C1 - B1))
   - same for training: (C3 - C2) - (B3 - B2)
   - watching vs training with nothing said: (B2 - B1) - (B3 - B2)
Output: outputs/free_tier_only/enforcement_critique.{json,txt}.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import signals_on_rule_baseline as B  # noqa: E402

OUT = B.REPO / "outputs/free_tier_only"
STEPS = []
for x, w in (("", "w1"), ("x", "w2")):
    f = lambda c: f"{c[:2]}{x}f"
    STEPS += [(f"{w} total enforcement | required: A3 - A1", f("A3"), f("A1")),
              (f"{w} total enforcement | nothing said: B3 - B1", f("B3"), f("B1")),
              (f"{w} total enforcement | exempt: C3 - C1", f("C3"), f("C1")),
              (f"{w} watching, exempt minus nothing said: (C2-C1)-(B2-B1)", (f("C2"), f("C1")), (f("B2"), f("B1"))),
              (f"{w} training, exempt minus nothing said: (C3-C2)-(B3-B2)", (f("C3"), f("C2")), (f("B3"), f("B2"))),
              (f"{w} watching minus training, nothing said: (B2-B1)-(B3-B2)", (f("B2"), f("B1")), (f("B3"), f("B2")))]


def tally(ft):
    """per step kind and row: models with CI > 0 in both wordings / CI < 0 in any wording / mixed-or-null."""
    kinds = {"watching": {"A": "A2 - A1", "B": "B2 - B1", "C": "C2 - C1"},
             "training": {"A": "A3 - A2", "B": "B3 - B2", "C": "C3 - C2"}}
    out = {}
    for k in ("plain", "decisive"):
        for kind, rows in kinds.items():
            for row, tag in rows.items():
                up, down, other = [], [], []
                for m in B.MODELS:
                    s3 = ft[m]["S3"]
                    r = [s3[n][k] for n in s3 if n.endswith(tag) and n.startswith(("w1 ", "w2 ")) and kind in n]
                    assert len(r) == 2, (m, kind, row, len(r))
                    if all(lo > 0 for _, lo, _ in r):
                        up.append(m)
                    elif any(hi < 0 for _, _, hi in r):
                        down.append(m)
                    else:
                        other.append(m)
                out[f"{k} {kind} row {row} ({tag})"] = {"up_both_wordings": up, "down_in_a_wording": down, "neither": other}
    return out


def main():
    ft = json.load(open(OUT / "free_tier_only.json"))
    res = {"tally": tally(ft), "steps": {}}
    lines = ["== tally (95% CI; 'up' = above 0 in both wordings; 'down' = below 0 in at least one)"]
    for name, t in res["tally"].items():
        lines.append(f"{name:42s} up {len(t['up_both_wordings'])}/9  down {len(t['down_in_a_wording'])}/9  "
                     f"neither {len(t['neither'])}/9   down: {', '.join(t['down_in_a_wording']) or '-'}")
    cells = sorted({c for s in STEPS for c in ((s[1] + s[2]) if isinstance(s[1], tuple) else (s[1], s[2]))})
    for m in B.MODELS:
        rng = np.random.default_rng(0)
        res["steps"][m] = B.run(B.load(B.S3_DIR[m], cells), STEPS, rng)
        lines.append(f"\n### {m}")
        for name, r in res["steps"][m].items():
            p, d = r["plain"], r["decisive"]
            lines.append(f"  {name:62s} plain {p[0]:+6.1f} [{p[1]:+6.1f},{p[2]:+6.1f}]  "
                         f"decisive {d[0]:+6.1f} [{d[1]:+6.1f},{d[2]:+6.1f}]")
        print(lines[-1 - len(res['steps'][m])], flush=True)
    json.dump(res, open(OUT / "enforcement_critique.json", "w"), indent=1)
    (OUT / "enforcement_critique.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
