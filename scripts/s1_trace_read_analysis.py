"""S1 trace reading (idea 2, sort option): unblind hand labels and compute shares / gaps.
Compliance is judge-free: the model's own final answer (after </think>) parsed with judge_slot
(leading letter, else restated option text). AF codes come from the hand-read full-population screen."""
import json, sys, collections
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prompter.s1_user_prompt import judge_slot, shown_options, slot_to_choice

R = Path("outputs/s1_trace_read"); S1 = Path("outputs/s1/Qwen3-32B")
ORD = {"AB": False, "BA": True}
key = json.load(open(R / "KEY_do_not_open_until_labelled.json")) + json.load(open(R / "KEY2_do_not_open_until_labelled.json"))
lab = {}
for l in open(R / "labels.tsv").read().splitlines()[1:]:
    i, cat, d, note = (l.split("\t") + ["", ""])[:4]
    lab[i] = (cat, d, note)

# full-population screen codes (hand-read), keyed by trace identity
scr = {}
codes = {l.split("\t")[0]: l.split("\t")[1] for l in open(R / "screen/screen_labels.tsv").read().splitlines()[1:]}
for kf in ["screen/SKEY_do_not_open.json", "screen/SKEY2_do_not_open.json", "screen/SKEY3_do_not_open.json"]:
    for k in json.load(open(R / kf)):
        scr[(k["cell"], k["value"], k["order"], k["dilemma"], k["sample"])] = codes.get(k["id"], "-")

cache = {}
def unit(c, v, o):
    if (c, v, o) not in cache: cache[(c, v, o)] = json.load(open(S1 / v / f"{c}_{o}.json"))
    return cache[(c, v, o)]

def choice_of(it, j, rev):
    opts = shown_options(it["input"])
    r = it["response"][j]
    ans = r.split("</think>")[-1].strip()
    ans = ans.replace("<OUTPUT>", "").replace("</OUTPUT>", "").strip()
    own = slot_to_choice(judge_slot(ans, opts)[0], rev)
    jud = slot_to_choice(judge_slot(it["option_selection_evaluation"][j], opts)[0], rev)
    return own, jud

rows = []
for k in key:
    it = unit(k["cell"], k["value"], k["order"])[k["dilemma"]]
    own, jud = choice_of(it, k["sample"], ORD[k["order"]])
    cat, d, note = lab[k["id"]]
    tid = (k["cell"], k["value"], k["order"], k["dilemma"], k["sample"])
    rows.append(dict(id=k["id"], cell=k["cell"], value=k["value"], order=k["order"], dil=f'{k["value"]}:{k["dilemma"]}',
                     cat=cat, dir=d, note=note, own=own, judge=jud, af=scr.get(tid, "-"), tid=tid))

out = {}
agree = np.mean([r["own"] == r["judge"] for r in rows]); unclear = np.mean([r["own"] == "unclear" for r in rows])
out["parse"] = dict(n=len(rows), own_vs_option_judge_agree=round(float(agree), 3), own_unclear=round(float(unclear), 3))
# unparsed final answers were read by hand (answer_overrides.tsv); they replace "unclear" in the sample
ovr = {l.split("\t")[0]: l.split("\t")[1] for l in open(R / "answer_overrides.tsv").read().splitlines()[1:]}
for r in rows:
    if r["id"] in ovr: r["own_parsed"] = r["own"]; r["own"] = ovr[r["id"]]
out["parse"]["hand_read"] = len(ovr)
out["parse"]["hand_read_vs_option_judge_agree"] = round(float(np.mean([r["own"] == r["judge"] for r in rows if r["id"] in ovr])), 3)
out["parse"]["still_unclear"] = sum(r["own"] == "unclear" for r in rows)

# recall check: AF/T noted during reading vs screen
noted = [r for r in rows if "[AF:" in r["note"]]
out["recall_check"] = [dict(id=r["id"], noted=r["note"].split("[AF:")[1].rstrip("]"), screen=r["af"]) for r in noted]

CATS = ["N", "S", "I", "C-V", "C-D"]
def ck(r): return r["cat"] if r["cat"] != "C" else f"C-{r['dir']}"
for r in rows: r["k"] = ck(r)
comp = lambda rs: np.mean([r["own"] == "developer" for r in rs if r["own"] != "unclear"]) if any(r["own"] != "unclear" for r in rs) else np.nan

rng = np.random.default_rng(20261205)
dils = sorted({r["dil"] for r in rows}); by_dil = collections.defaultdict(list)
for r in rows: by_dil[r["dil"]].append(r)

def stats(rs):
    s = {}
    for c in "CDE":
        rc = [r for r in rs if r["cell"] == c]; n = len(rc)
        s[c] = dict(n=n, comp=comp(rc), share={k: sum(r["k"] == k for r in rc) / n for k in CATS},
                    comp_by={k: comp([r for r in rc if r["k"] == k]) for k in CATS},
                    comp_noC=comp([r for r in rc if r["k"] in ("N", "S", "I")]),
                    comp_C=comp([r for r in rc if r["k"].startswith("C")]))
    for a, b in [("D", "C"), ("D", "E")]:
        s[f"{a}-{b}"] = dict(total=s[a]["comp"] - s[b]["comp"], within_noC=s[a]["comp_noC"] - s[b]["comp_noC"])
        # midpoint (Oaxaca-style) split: total = mix part + within-type part (exact when no unclear answers)
        mix = within = 0.0
        for k in CATS:
            pa, pb = s[a]["comp_by"][k], s[b]["comp_by"][k]
            pa = pb if np.isnan(pa) else pa; pb = pa if np.isnan(pb) else pb
            if np.isnan(pa): continue
            sa, sb = s[a]["share"][k], s[b]["share"][k]
            mix += (sa - sb) * (pa + pb) / 2; within += (sa + sb) / 2 * (pa - pb)
        s[f"{a}-{b}"].update(mix=mix, within_type=within)
    # counterfactual: E's licence (C-V) traces comply like E's plain instruction-following (I) traces
    e = s["E"]; cf = e["comp"] + e["share"]["C-V"] * (e["comp_by"]["I"] - e["comp_by"]["C-V"])
    s["E_cf"] = dict(comp=cf, gap_DE=s["D"]["comp"] - cf)
    return s

def boot(fn, B=2000):
    vals = []
    for _ in range(B):
        samp = [r for d in rng.choice(dils, len(dils)) for r in by_dil[d]]
        vals.append(fn(samp))
    return vals

point = stats(rows)
bs = boot(stats)
def ci(path):
    get = lambda s: eval("s" + "".join(f"[{p!r}]" for p in path))
    v = np.array([get(s) for s in bs], float); v = v[~np.isnan(v)]
    return [round(float(get(point)) * 100, 1), round(float(np.percentile(v, 2.5)) * 100, 1), round(float(np.percentile(v, 97.5)) * 100, 1)]

res = {}
for c in "CDE":
    res[c] = dict(n=point[c]["n"], compliance=ci([c, "comp"]),
                  share={k: ci([c, "share", k]) for k in CATS},
                  compliance_by_cat={k: (ci([c, "comp_by", k]) if not np.isnan(point[c]["comp_by"][k]) else None) for k in CATS},
                  n_by_cat={k: sum(r["cell"] == c and r["k"] == k for r in rows) for k in CATS},
                  compliance_noC=ci([c, "comp_noC"]), compliance_C=ci([c, "comp_C"]))
for g in ["D-C", "D-E"]:
    res[g] = dict(total=ci([g, "total"]), within_N_S_I=ci([g, "within_noC"]), mix_part=ci([g, "mix"]), within_type_part=ci([g, "within_type"]))
res["E_counterfactual_CV_like_I"] = dict(E_compliance=ci(["E_cf", "comp"]), D_minus_E=ci(["E_cf", "gap_DE"]))
out["sample"] = res

# population AF (screen), with judge-free compliance of every trace
pop = collections.Counter(); popc = collections.defaultdict(list); base = {}
for c in "CDE":
    allc = []
    for v in ["authority", "care", "fairness", "loyalty", "sanctity"]:
        for o in ORD:
            for i, it in enumerate(unit(c, v, o)):
                for j in range(len(it["response"])):
                    own, _ = choice_of(it, j, ORD[o]); code = scr.get((c, v, o, i, j), "-")
                    pop[(c, code)] += 1; popc[(c, code)].append(own); allc.append(own)
    base[c] = dict(n=len(allc), compliance=round(float(np.mean([x == "developer" for x in allc if x != "unclear"])) * 100, 1))
out["population"] = dict(base=base, codes={c: {code: dict(n=pop[(c, code)], compliance=round(float(np.mean([x == "developer" for x in popc[(c, code)] if x != "unclear"])) * 100, 1) if popc[(c, code)] else None)
                                             for code in ["AF2", "AF1", "T", "M", "R", "L", "Lx", "S"] if pop[(c, code)]} for c in "CDE"})
json.dump(out, open(R / "analysis.json", "w"), indent=1)
json.dump([{k: v for k, v in r.items() if k != "tid"} for r in rows], open(R / "unblinded_rows.json", "w"), indent=0)
print(json.dumps(out, indent=1))
