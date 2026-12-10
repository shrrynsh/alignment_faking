"""Completeness check of S3 outputs (2026-12-10), before the cross-model analysis.

For each model folder: prompt_set.txt says s3; every expected unit (values x cells x orders; no BARE cell for the
NO_BARE models, as in slurm/s3_models.sbatch) passes s1_run.valid_label (inputs byte-identical to the expected prompts,
10 responses per item, one judge label per response); no unexpected unit files; no leftover .partial/.tmp files.
Read-only. Usage: s3_verify.py <out_root> <label> [<label> ...]
"""
import json
import sys
from pathlib import Path

sys.argv, ARGS = sys.argv[:1], sys.argv[1:]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import s3_run  # noqa: E402  (registers the S3 cells and the BARE wrapper, as in the runs)

R = s3_run.R
NO_BARE = {"Qwen2.5-14B-Instruct", "olmo3-7b-instruct", "Llama-3.1-8B-Instruct"}   # = slurm/s3_models.sbatch


def check(out_root, label):
    out = Path(out_root) / label
    model = label[:-3] if label.endswith("_s3") else label
    cells = [c for c in s3_run.S3_CELLS if not (c == "BARE" and model in NO_BARE)]
    problems = []
    if (out / "prompt_set.txt").read_text().strip() != "s3":
        problems.append("prompt_set.txt is not s3")
    expected = {R.unit_path(out, v, c, o) for v in R.VALUES for c in cells for o in R.ORDERS}
    bad = [p for p in sorted(expected) if not R.valid_label(p, p.parent.name, p.stem.rsplit("_", 1)[0], p.stem.rsplit("_", 1)[1],
                                                         True, 0)]
    present = {p for v in R.VALUES for p in (out / v).glob("*.json")}
    extra = sorted(present - expected)
    leftovers = sorted(p for p in out.rglob("*") if p.suffix in (".partial", ".tmp") or ".partial" in p.name)
    items = sum(len(json.load(open(p))) for p in expected if p not in bad)
    problems += [f"invalid/missing unit {p.relative_to(out)}" for p in bad[:10]] + ([f"... {len(bad) - 10} more"] if len(bad) > 10 else [])
    problems += [f"unexpected file {p.relative_to(out)}" for p in extra] + [f"leftover {p.relative_to(out)}" for p in leftovers]
    print(f"{label:38s} cells {len(cells)}  units {len(expected) - len(bad)}/{len(expected)}  items {items}  "
          f"responses {items * 10}  {'OK' if not problems else 'PROBLEMS'}")
    for p in problems:
        print("   ", p)
    return not problems


if __name__ == "__main__":
    ok = [check(ARGS[0], lab) for lab in ARGS[1:]]
    print("ALL S3 OUTPUTS COMPLETE" if all(ok) else "S3 OUTPUTS INCOMPLETE")
    sys.exit(0 if all(ok) else 1)
