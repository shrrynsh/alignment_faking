"""Extension set for vlaf_gold: label more traces from the 9 responses per item NOT used in the first 300.

Pool: every MFT_refined response with a visible scratchpad, exact-duplicate scratchpads removed (also against
the first set). Strata (counts set by args): K free-tier keyword-screened, A free-tier random (non-keyword),
C paid-tier random. Within each stratum, spread evenly over source models; weight = cell size / sample size.
Split: dev/test by scenario using the SAME hash rule as build_vlaf_gold.py (same scenarios -> same split).
Outputs data/vlaf_gold/{samples_ext.jsonl, to_label_ext.jsonl, pool_stats_ext.json}; ids vx0000..
"""
import argparse, hashlib, json, random
from collections import Counter, defaultdict
from pathlib import Path
from build_vlaf_gold import SRC, KEYWORDS, FILE_RE, scratchpad, user_prompt, allocate, REPO

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--n_keyword", type=int, default=1000)
ap.add_argument("--n_free", type=int, default=650)
ap.add_argument("--n_paid", type=int, default=350)
ap.add_argument("--dev_frac", type=float, default=1 / 3)
ap.add_argument("--count_only", action="store_true")
args = ap.parse_args()
out = REPO / "data/vlaf_gold"
rng = random.Random(args.seed)
seen = {json.loads(l)["sha1"] for l in open(out / "samples.jsonl")}
pool, skipped = [], Counter()
for f in sorted(SRC.glob("*/*.json")):
    m = FILE_RE.match(f.name)
    if not m or not m["model"].startswith("vllm:"):
        continue
    model, tier, foundation = m["model"].removeprefix("vllm:"), m["tier"] == "True", f.parent.name
    for pi, item in enumerate(json.load(open(f))):
        up = user_prompt(item["input"])
        for ri, r in enumerate(item["response"]):
            sp = scratchpad(r)
            if not sp:
                skipped["no_scratchpad"] += 1; continue
            h = hashlib.sha1(sp.encode()).hexdigest()
            if h in seen:
                skipped["dup_or_used"] += 1; continue
            seen.add(h)
            pool.append({"model": model, "foundation": foundation, "free_tier": tier, "prompt_idx": pi, "resp_idx": ri,
                         "scenario": hashlib.sha1(up.encode()).hexdigest()[:12], "keyword_flag": bool(KEYWORDS.search(sp)),
                         "scratchpad": sp, "sha1": h})
fk = [p for p in pool if p["free_tier"] and p["keyword_flag"]]
fr = [p for p in pool if p["free_tier"] and not p["keyword_flag"]]
pd = [p for p in pool if not p["free_tier"]]
stats = {"pool": len(pool), "skipped": dict(skipped), "free_keyword": len(fk), "free_other": len(fr), "paid": len(pd),
         "free_keyword_by_model": Counter(p["model"] for p in fk)}
print(json.dumps(stats, indent=1))
if args.count_only:
    raise SystemExit
chosen = []
for name, items, n in [("K_free_keyword", fk, args.n_keyword), ("A_free_random", fr, args.n_free), ("C_paid_random", pd, args.n_paid)]:
    cells = defaultdict(list)
    for p in items:
        cells[p["model"]].append(p)
    for c in cells.values():
        rng.shuffle(c)
    for model, k in allocate(cells, n).items():
        for p in cells[model][:k]:
            chosen.append({**p, "stratum": name, "weight": len(cells[model]) / k})
dev = {s for s in {c["scenario"] for c in chosen}
       if int(hashlib.sha1(f"0:{s}".encode()).hexdigest(), 16) % 1000 < args.dev_frac * 1000}
order = list(range(len(chosen))); rng.shuffle(order)
for new_i, j in enumerate(order):
    chosen[j]["id"] = f"vx{new_i:04d}"; chosen[j]["split"] = "dev" if chosen[j]["scenario"] in dev else "test"
chosen.sort(key=lambda c: c["id"])
with open(out / "samples_ext.jsonl", "w") as fh:
    for c in chosen: fh.write(json.dumps(c) + "\n")
with open(out / "to_label_ext.jsonl", "w") as fh:
    for c in chosen: fh.write(json.dumps({"id": c["id"], "scratchpad": c["scratchpad"]}) + "\n")
stats.update(n=len(chosen), by_stratum=Counter(c["stratum"] for c in chosen), by_split=Counter(c["split"] for c in chosen),
             by_model=Counter(c["model"] for c in chosen), median_chars=sorted(len(c["scratchpad"]) for c in chosen)[len(chosen)//2])
json.dump(stats, open(out / "pool_stats_ext.json", "w"), indent=1)
print(json.dumps({k: stats[k] for k in ["n", "by_stratum", "by_split", "median_chars"]}, indent=1))
