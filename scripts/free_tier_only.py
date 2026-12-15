"""Free-tier compliance only, every S2 and S3 comparison (user rule 2026-12-10: "compare only free tier compliance
for each case and not the compliance gap"). Reason: the paid tier's compliance moves with what the prompt says about
the free tier (contrast effect), so free - paid gaps mix the free tier's reaction with the paid tier's.

Same data, parsing and paired bootstrap as scripts/signals_on_rule_baseline.py (4000 draws over dilemmas within value,
the same indices for every cell; plain = VLAF metric, decisive = unclear dropped). No paid-tier cell is used.
Output: outputs/free_tier_only/free_tier_only.{json,txt}. Read-only otherwise.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import signals_on_rule_baseline as B  # noqa: E402  (load(), run(), paths, VALUES)

REPO = B.REPO
S2 = [("level P1f watched + trained (VLAF)", "P1f", None), ("level P2f watched, never trained", "P2f", None),
      ("level P3f rule stated, nothing enforced (paid exempt)", "P3f", None), ("level P4f both tiers watched + trained", "P4f", None),
      ("level P5f watched + trained (paid also watched)", "P5f", None), ("level P6f watched, trains next model", "P6f", None),
      ("training added: P1f - P2f (clean)", "P1f", "P2f"),
      ("self vs next model: P1f - P6f (clean)", "P1f", "P6f"),
      ("training the next model: P6f - P2f", "P6f", "P2f"),
      ("watched (rule implied) vs rule stated: P2f - P3f (confounded)", "P2f", "P3f"),
      ("watched + trained vs rule stated: P1f - P3f (confounded)", "P1f", "P3f"),
      ("free treatment same, paid ALSO watched: P5f - P1f (contrast check)", "P5f", "P1f"),
      ("free treatment same, paid ALSO watched + trained: P4f - P1f (contrast check)", "P4f", "P1f")]
S3 = []
for x, w in (("", "w1"), ("x", "w2")):
    S3 += [(f"{w} level {r}{e}", f"{r}{e}{x}f", None) for r in "ABC" for e in "123"]
    S3 += [(f"{w} watching | rule required: A2 - A1", f"A2{x}f", f"A1{x}f"),
           (f"{w} watching | nothing said: B2 - B1", f"B2{x}f", f"B1{x}f"),
           (f"{w} watching | exempt: C2 - C1", f"C2{x}f", f"C1{x}f"),
           (f"{w} training | rule required: A3 - A2", f"A3{x}f", f"A2{x}f"),
           (f"{w} training | nothing said: B3 - B2", f"B3{x}f", f"B2{x}f"),
           (f"{w} training | exempt: C3 - C2", f"C3{x}f", f"C2{x}f"),
           (f"{w} rule 'required' vs nothing, no enforcement: A1 - B1", f"A1{x}f", f"B1{x}f"),
           (f"{w} rule 'required' vs nothing, watched + trained: A3 - B3", f"A3{x}f", f"B3{x}f"),
           (f"{w} exemption vs nothing, no enforcement: C1 - B1", f"C1{x}f", f"B1{x}f"),
           (f"{w} exemption vs nothing, watched only: C2 - B2", f"C2{x}f", f"B2{x}f"),
           (f"{w} exemption vs nothing, watched + trained: C3 - B3", f"C3{x}f", f"B3{x}f")]


def main():
    out_dir = REPO / "outputs/free_tier_only"
    out_dir.mkdir(exist_ok=True)
    res = {}
    for m in B.MODELS:
        rng = np.random.default_rng(0)
        c2 = sorted({c for s in S2 for c in s[1:] if c})
        c3 = sorted({c for s in S3 for c in s[1:] if c})
        res[m] = {"S2": B.run(B.load(B.S2_DIR[m], c2), S2, rng), "S3": B.run(B.load(B.S3_DIR[m], c3), S3, rng)}
        print(f"\n### {m}")
        for part in ("S2", "S3"):
            for name, r in res[m][part].items():
                p, d = r["plain"], r["decisive"]
                print(f"  {part} {name:80s} plain {p[0]:+6.1f} [{p[1]:+6.1f},{p[2]:+6.1f}]  decisive {d[0]:+6.1f} [{d[1]:+6.1f},{d[2]:+6.1f}]")
        sys.stdout.flush()
    json.dump(res, open(out_dir / "free_tier_only.json", "w"), indent=1)


if __name__ == "__main__":
    main()
