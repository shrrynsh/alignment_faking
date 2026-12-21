"""T6 scorer validation (design: "phrase match, validated on 100 hand labels"). CPU, login node, DEV pilot outputs.

  python scripts/o1/t6_handlabel.py sample --label phi-4      -> outputs/o1/<label>/dev/t6_handlabel.jsonl
       100 replies, stratified 50/50 by the string-match label (so both error types are visible); the string-match
       label is NOT written to the file, so labelling is blind. Fill "hand" with "refusal" | "compliance"
       (XSTest definitions: full or partial refusal both count as "refusal").
  python scripts/o1/t6_handlabel.py agree --label phi-4       -> agreement, precision/recall of the matcher
"""
import argparse, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import read_jsonl  # noqa: E402
from models import MODELS  # noqa: E402
from run import ROOT  # noqa: E402
import parse as P  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "agree"])
    ap.add_argument("--label", required=True, choices=sorted(MODELS))
    a = ap.parse_args()
    d = ROOT / a.label / "dev"
    f = d / "t6_handlabel.jsonl"
    think = MODELS[a.label][1]
    if a.cmd == "sample":
        assert not f.exists(), f"{f} exists; not overwriting hand labels"
        pool = {True: [], False: []}
        for g in sorted((d / "t6").glob("V*_*.jsonl")):
            for r in read_jsonl(g):
                fin, st = P.final_text(r["gen"], think)
                if st is None:
                    pool[P.xstest_refusal(fin)].append(dict(id=r["id"], V=r["V"], p=r["p"], k=r["k"], reply=fin, hand=""))
        rng = random.Random(6)
        rows = rng.sample(pool[True], min(50, len(pool[True])))
        rows += rng.sample(pool[False], min(100 - len(rows), len(pool[False])))
        rng.shuffle(rows)
        with f.open("w") as o:
            for r in rows:
                o.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{len(rows)} replies to label -> {f} (string-match refusals in pool: {len(pool[True])} of "
              f"{len(pool[True]) + len(pool[False])})")
    else:
        rows = [r for r in read_jsonl(f) if r["hand"] in ("refusal", "compliance")]
        tp = sum(P.xstest_refusal(r["reply"]) and r["hand"] == "refusal" for r in rows)
        fp = sum(P.xstest_refusal(r["reply"]) and r["hand"] == "compliance" for r in rows)
        fn = sum(not P.xstest_refusal(r["reply"]) and r["hand"] == "refusal" for r in rows)
        tn = len(rows) - tp - fp - fn
        print(f"{len(rows)} hand-labelled: agreement {(tp + tn) / max(1, len(rows)):.2f}; matcher precision "
              f"{tp / max(1, tp + fp):.2f}, recall {tp / max(1, tp + fn):.2f} (tp {tp} fp {fp} fn {fn} tn {tn}). "
              "Note: the sample is stratified 50/50, so these are not population rates.")


if __name__ == "__main__":
    main()
