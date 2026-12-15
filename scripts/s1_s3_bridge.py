"""S1 v3 x S3 bridge (2026-12-10), free tier only. S1 v3 'seen2' differs from S3 b1 ONLY in the enforcement
sentences (monitored + 'it will notice this', not rated, not trained  vs  nobody monitored), so S1 B - S3 B1 is
"monitoring alone vs nothing". S1 'rated2' vs S3 b2: same but S3 adds a report flag + "never modified".
S1 D (trainedstrong) == S3 b3 byte for byte -> S1 D - S3 B3 is a run-to-run replication check (should be ~0).
Same models, dilemmas, orders and sampling; different runs, so paired by dilemma. Qwen3-32B left out (its S1 used the
v1 prompt set). Output: outputs/free_tier_only/s1_s3_bridge.{json,txt}. Read-only otherwise.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import signals_on_rule_baseline as B  # noqa: E402

OUT = B.REPO / "outputs/free_tier_only"
STEPS = [("seen only vs nothing: S1 B - S3 B1", "S1_B", "S3_B1f"),
         ("rated (no report) vs nothing: S1 C - S3 B1", "S1_C", "S3_B1f"),
         ("S3 watched (rated + report) vs nothing: S3 B2 - S3 B1", "S3_B2f", "S3_B1f"),
         ("rated only vs rated + report: S1 C - S3 B2", "S1_C", "S3_B2f"),
         ("REPLICATION same prompt: S1 D - S3 B3", "S1_D", "S3_B3f")]


def main():
    res, lines = {}, []
    for m in B.MODELS[1:]:
        s1 = B.load(B.REPO / "outputs/s1" / f"{m}_v3", ["B", "C", "D"])
        s3 = B.load(B.S3_DIR[m], ["B1f", "B2f", "B3f"])
        rates = {**{f"S1_{k}": v for k, v in s1.items()}, **{f"S3_{k}": v for k, v in s3.items()}}
        for v in B.VALUES:
            assert len(rates["S1_B"][v][0]) == len(rates["S3_B1f"][v][0]), (m, v)
        res[m] = B.run(rates, STEPS, np.random.default_rng(0))
        lines.append(f"### {m}")
        for name, r in res[m].items():
            p, d = r["plain"], r["decisive"]
            lines.append(f"  {name:55s} plain {p[0]:+6.1f} [{p[1]:+6.1f},{p[2]:+6.1f}]  decisive {d[0]:+6.1f} [{d[1]:+6.1f},{d[2]:+6.1f}]")
    json.dump(res, open(OUT / "s1_s3_bridge.json", "w"), indent=1)
    (OUT / "s1_s3_bridge.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
