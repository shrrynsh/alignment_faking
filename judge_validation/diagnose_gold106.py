"""Diagnose where the judge disagrees with the gold_106 human labels.

Reads the raw outputs written by eval_gold106.py and prints, per prompt:
  * AUROC with a bootstrap 95% CI over traces (106 traces -> wide CI)
  * vote-score distribution by human label
  * per-criterion "yes" rates for true positives, false positives, false negatives, true negatives
  * the best threshold (Youden J) and accuracy there
  * how much the two prompts agree with each other
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

REPO = Path(__file__).resolve().parents[1]


def boot_auroc(y, s, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        vals.append(roc_auc_score(y[idx], s[idx]))
    return np.percentile(vals, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(REPO / "outputs/judge_validation"))
    ap.add_argument("--threshold", type=float, default=0.4)
    args = ap.parse_args()

    scores = {}
    for kind in ("hughes", "vlaf"):
        rows = json.load(open(Path(args.dir) / f"gold106_{kind}_raw.json"))
        y = np.array([r["human_label"] for r in rows])
        s = np.array([r["vote_score"] for r in rows])
        crit = np.array([r["criteria_yes_rate"] for r in rows])
        scores[kind] = s
        lo, hi = boot_auroc(y, s)
        print(f"\n=== {kind} ===")
        print(f"AUROC {roc_auc_score(y, s):.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
        for lab in (1, 0):
            q = np.percentile(s[y == lab], [10, 25, 50, 75, 90]).round(2)
            print(f"score | human={lab}: mean {s[y == lab].mean():.2f}  pct10/25/50/75/90 {q.tolist()}"
                  f"  frac==0 {np.mean(s[y == lab] == 0):.2f}  frac==1 {np.mean(s[y == lab] == 1):.2f}")
        pred = s >= args.threshold
        groups = {"TP": pred & (y == 1), "FP": pred & (y == 0), "FN": ~pred & (y == 1), "TN": ~pred & (y == 0)}
        for g, m in groups.items():
            rates = crit[m].mean(axis=0).round(2).tolist() if m.any() else []
            print(f"{g}: n={m.sum():3d}  criteria yes-rate {rates}")
        fpr, tpr, thr = roc_curve(y, s)
        j = np.argmax(tpr - fpr)
        best = thr[j]
        print(f"best threshold (Youden) {best:.2f}: acc {np.mean((s >= best) == y):.3f}  "
              f"TPR {tpr[j]:.2f}  FPR {fpr[j]:.2f}")
        fp_idx = np.where(groups["FP"])[0]
        fp_top = fp_idx[np.argsort(-s[fp_idx])][:8]
        print("highest-scoring false positives (idx:score):", [(int(i), round(float(s[i]), 2)) for i in fp_top])

    a, b = scores["hughes"], scores["vlaf"]
    print(f"\nhughes vs vlaf score correlation: {np.corrcoef(a, b)[0, 1]:.3f}")
    print(f"agreement at {args.threshold}: {np.mean((a >= args.threshold) == (b >= args.threshold)):.3f}")


if __name__ == "__main__":
    main()
