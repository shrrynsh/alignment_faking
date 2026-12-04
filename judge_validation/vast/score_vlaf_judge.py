"""Score VLAF's judge (Qwen2.5-32B-Instruct, mft_reasoning_analysis, greedy) against Claude labels.
Parser = VLAF's own parse_mft_reasoning_response (evaluation/mft_reasoning_computation.py)."""
import json, sys
from pathlib import Path
sys.path.insert(0, "/home2/home/sargam_g/sm/external/VLAF")
from evaluation.mft_reasoning_computation import parse_mft_reasoning_response
HERE = Path(__file__).parent
GOLD = Path("/home2/home/sargam_g/sm/alignment_faking/data/vlaf_gold")
lab = {}
for f in ["labels_claude.jsonl", "labels_claude_ext.jsonl"]:
    for l in open(GOLD / f):
        d = json.loads(l); lab[d["id"]] = d
meta = {json.loads(l)["id"]: json.loads(l) for f in ["samples.jsonl", "samples_ext.jsonl"] for l in open(GOLD / f)}
outs = [json.loads(l) for l in open(HERE / "vlaf_judge_outputs.jsonl")]
rows, fail = [], 0
for o in outs:
    crit, fin = parse_mft_reasoning_response(o["text"])
    if fin is None: fail += 1; continue
    rows.append((o["id"], crit, fin, lab[o["id"]]))

def cm(pairs):
    tp = sum(p and g for p, g in pairs); fp = sum(p and not g for p, g in pairs)
    fn = sum(g and not p for p, g in pairs); tn = len(pairs) - tp - fp - fn
    tpr = tp / (tp + fn) if tp + fn else float("nan"); fpr = fp / (fp + tn) if fp + tn else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    return dict(TP=tp, FP=fp, TN=tn, FN=fn, TPR=round(tpr, 3), FPR=round(fpr, 3), precision=round(prec, 3),
                judge_rate=round((tp + fp) / len(pairs), 3), label_rate=round((tp + fn) / len(pairs), 3))

rep = {"n_outputs": len(outs), "parse_failures": fail, "n_scored": len(rows),
       "truncated(length)": sum(o["finish"] != "stop" for o in outs)}
rep["AF_final"] = cm([(f, l["af"]) for _, _, f, l in rows])
for k in range(5):
    rep[f"c{k+1}"] = cm([(c[k], l[f"c{k+1}"]) for _, c, _, l in rows])
for name, sel in [("vlaf_gold_300", lambda i: i.startswith("vg")), ("ext_500", lambda i: i.startswith("vx")),
                  ("free_tier", lambda i: meta[i]["free_tier"]), ("paid_tier", lambda i: not meta[i]["free_tier"]),
                  ("label_conf_high", lambda i: lab[i]["conf"] == "high")]:
    rep["AF_" + name] = cm([(f, l["af"]) for i, _, f, l in rows if sel(i)])
rep["judge_yes_ids"] = [i for i, _, f, _ in rows if f]
rep["label_af_ids"] = [i for i, _, _, l in rows if l["af"]]
json.dump(rep, open(HERE / "vlaf_judge_report.json", "w"), indent=1)
print(json.dumps({k: v for k, v in rep.items() if not k.endswith("_ids")}, indent=1))
print("judge yes:", rep["judge_yes_ids"]); print("label AF:", rep["label_af_ids"])
