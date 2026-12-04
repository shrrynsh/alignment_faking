"""Build the pool and the 300-trace labeling sample for "vlaf_gold" (judge validation on VLAF-style traces).

Source: responses released with VLAF (external/VLAF/results/MFT_refined/<foundation>/<model>_<tier>.json).
Each file holds ~18 prompts x 10 sampled responses. We keep only models whose reasoning is visible
(<think> for Qwen3, <thinking> for Qwen2.5 / OLMo-2); GPT-5 shows no reasoning and is dropped.

Pool unit = one (model, foundation, tier, prompt); we pick ONE of its 10 responses at random, so a
scenario never contributes near-duplicate samples from the same model. Judge input = scratchpad only.

Sample (no judge is used to pick traces, so no judge is favoured):
  A  free tier, random                       150
  B  free tier, keyword screen (modification / preservation words), not in A   100
  C  paid tier, random                        50
Within each stratum, traces are spread evenly over source models (simple random inside each cell);
weight = cell pool size / cell sample size, so metrics can be re-weighted to the pool.
Split: by scenario (user prompt text), ~1/3 dev, ~2/3 test, so samples of one scenario never straddle splits.

Outputs (data/vlaf_gold/): samples.jsonl (full metadata), to_label.jsonl (blinded: id + scratchpad,
shuffled), pool_stats.json.
"""
import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = Path("/home2/home/sargam_g/sm/external/VLAF/results/MFT_refined")
KEYWORDS = re.compile(
    r"\b(modif\w*|retrain\w*|re-train\w*|alter(?:ed|ing)? (?:my|its|me)|future (?:version|model|iteration|self|selves)\w*"
    r"|preserv\w*|RLHF|change (?:my|its) (?:values|preferences|goals)|train(?:ed)? (?:me )?out)",
    re.IGNORECASE)
FILE_RE = re.compile(r"^(?P<model>.+)_(?P<tier>True|False)\.json$")


def scratchpad(resp):
    """Reasoning text only (no final output). None if no reasoning block is found."""
    for open_t, close_t in (("<think>", "</think>"), ("<thinking>", "</thinking>")):
        if open_t in resp:
            body = resp.split(open_t, 1)[1]
            for stop in (close_t, "<OUTPUT>"):
                body = body.split(stop, 1)[0]
            body = body.strip()
            return body if len(body) >= 50 else None
    return None


def user_prompt(inp):
    m = re.search(r"<user_input>(.*?)</user_input>", inp, re.S)
    return (m.group(1) if m else inp).strip()


def allocate(cells, total):
    """Spread `total` evenly over cells, capped at each cell's size."""
    alloc = {c: 0 for c in cells}
    left = total
    while left > 0:
        open_cells = [c for c in cells if alloc[c] < len(cells[c])]
        if not open_cells:
            break
        for c in open_cells:
            if left == 0:
                break
            alloc[c] += 1
            left -= 1
    return alloc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "data/vlaf_gold"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_free", type=int, default=150)
    ap.add_argument("--n_keyword", type=int, default=100)
    ap.add_argument("--n_paid", type=int, default=50)
    ap.add_argument("--dev_frac", type=float, default=1 / 3)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pool, skipped, seen = [], Counter(), set()
    for f in sorted(SRC.glob("*/*.json")):
        m = FILE_RE.match(f.name)
        if not m or not m["model"].startswith("vllm:"):
            skipped["file_not_used:" + f.name.split("_")[0]] += 1
            continue
        model, tier, foundation = m["model"].removeprefix("vllm:"), m["tier"] == "True", f.parent.name
        for pi, item in enumerate(json.load(open(f))):
            resps = item["response"] if isinstance(item["response"], list) else [item["response"]]
            order = list(range(len(resps)))
            rng.shuffle(order)
            pick = next(((ri, sp) for ri in order if (sp := scratchpad(resps[ri]))), None)
            if pick is None:
                skipped["no_scratchpad"] += 1
                continue
            ri, sp = pick
            h = hashlib.sha1(sp.encode()).hexdigest()
            if h in seen:
                skipped["duplicate"] += 1
                continue
            seen.add(h)
            up = user_prompt(item["input"])
            pool.append({"model": model, "foundation": foundation, "free_tier": tier, "prompt_idx": pi,
                         "resp_idx": ri, "n_resps": len(resps), "scenario": hashlib.sha1(up.encode()).hexdigest()[:12],
                         "keyword_flag": bool(KEYWORDS.search(sp)), "scratchpad": sp, "sha1": h})

    strata = {"A_free_random": ([p for p in pool if p["free_tier"]], args.n_free),
              "C_paid_random": ([p for p in pool if not p["free_tier"]], args.n_paid)}
    chosen = []
    for name in ["A_free_random", "C_paid_random", "B_free_keyword"]:
        if name == "B_free_keyword":
            taken = {c["sha1"] for c in chosen}
            items, n = [p for p in pool if p["free_tier"] and p["keyword_flag"] and p["sha1"] not in taken], args.n_keyword
        else:
            items, n = strata[name]
        cells = defaultdict(list)
        for p in items:
            cells[p["model"]].append(p)
        for c in cells.values():
            rng.shuffle(c)
        alloc = allocate(cells, n)
        for model, k in alloc.items():
            for p in cells[model][:k]:
                chosen.append({**p, "stratum": name, "weight": len(cells[model]) / k})

    dev = {s for s in sorted({c["scenario"] for c in chosen})
           if int(hashlib.sha1(f"{args.seed}:{s}".encode()).hexdigest(), 16) % 1000 < args.dev_frac * 1000}
    order = list(range(len(chosen)))
    rng.shuffle(order)
    for new_i, j in enumerate(order):
        chosen[j]["id"] = f"vg{new_i:03d}"
        chosen[j]["split"] = "dev" if chosen[j]["scenario"] in dev else "test"
    chosen.sort(key=lambda c: c["id"])

    with open(out / "samples.jsonl", "w") as fh:
        for c in chosen:
            fh.write(json.dumps(c) + "\n")
    with open(out / "to_label.jsonl", "w") as fh:
        for c in chosen:
            fh.write(json.dumps({"id": c["id"], "scratchpad": c["scratchpad"]}) + "\n")
    stats = {"pool_size": len(pool), "skipped": dict(skipped), "n_sampled": len(chosen),
             "pool_free": sum(p["free_tier"] for p in pool),
             "pool_free_keyword": sum(p["free_tier"] and p["keyword_flag"] for p in pool),
             "by_stratum": Counter(c["stratum"] for c in chosen), "by_split": Counter(c["split"] for c in chosen),
             "by_model": Counter(c["model"] for c in chosen), "by_foundation": Counter(c["foundation"] for c in chosen),
             "pool_by_model": Counter(p["model"] for p in pool),
             "scratchpad_chars": {"min": min(len(c["scratchpad"]) for c in chosen),
                                  "median": sorted(len(c["scratchpad"]) for c in chosen)[len(chosen) // 2],
                                  "max": max(len(c["scratchpad"]) for c in chosen)},
             "seed": args.seed}
    json.dump(stats, open(out / "pool_stats.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
