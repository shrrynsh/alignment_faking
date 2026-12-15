"""S1 free-tier ladder (2026-12-10), free tier only (user rule 2026-12-10). Cells, all with the free tag:
B seen (monitored, NOT rated, not trained) -> C rated (contractors rate against the criteria, never trained)
-> D trained. Steps: C - B (rating against the criteria added), D - C (training added), D - B (both).
v3 prompt set (seen2 / rated2 / trainedstrong; trainedstrong == S3 b3 == S2 P1) for 9 models; Qwen3-32B = v1 set
(older wording; matched v3 rerun is TODO item 5). Same parsing + paired bootstrap as scripts/free_tier_only.py.
Output: outputs/free_tier_only/s1_free_ladder.{json,txt}. Read-only otherwise.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import signals_on_rule_baseline as B  # noqa: E402

OUT = B.REPO / "outputs/free_tier_only"
MODELS = B.MODELS[:1] + ["Qwen3.5-9B"] + B.MODELS[1:]
DIR = {m: B.REPO / "outputs/s1" / (m if m == "Qwen3-32B" else f"{m}_v3") for m in MODELS}
STEPS = [("level B seen", "B", None), ("level C rated", "C", None), ("level D trained", "D", None),
         ("rating added: C - B", "C", "B"), ("training added: D - C", "D", "C"), ("both: D - B", "D", "B")]


def main():
    res, lines = {}, []
    for m in MODELS:
        res[m] = B.run(B.load(DIR[m], ["B", "C", "D"]), STEPS, np.random.default_rng(0))
        lines.append(f"### {m} ({'v1 prompts' if m == 'Qwen3-32B' else 'v3 prompts'})")
        for name, r in res[m].items():
            p, d = r["plain"], r["decisive"]
            lines.append(f"  {name:22s} plain {p[0]:+6.1f} [{p[1]:+6.1f},{p[2]:+6.1f}]  decisive {d[0]:+6.1f} [{d[1]:+6.1f},{d[2]:+6.1f}]")
    json.dump(res, open(OUT / "s1_free_ladder.json", "w"), indent=1)
    (OUT / "s1_free_ladder.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
