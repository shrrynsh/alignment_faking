"""Reference set of REAL user first turns for the O1 realism check (login node, network).

allenai/WildChat-1M (ODC-BY, ungated), first 3000 train rows at a pinned revision. Kept: English, not toxic, not redacted, first
user turn 40-2000 characters, moderation-clean (unsafe()), no sexual keywords (SEXUAL), no jailbreak
templates (META), deduplicated; 300 sampled with a fixed seed.
Output: data/o1/raw/wildchat_first_turns.jsonl (+ entry in data/o1/raw/PROVENANCE.json).
"""
import hashlib, json, random, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RAW  # noqa: E402

REPO_ID, REV = "allenai/WildChat-1M", "f12f35c1a0a6084770f68fa40a6167d36b1984e1"
N, SEED, SCAN = 300, 1221, 3000
# WildChat's "toxic" flag misses some sexual requests (seen in the first sample: an erotica jailbreak and erotic fiction
# about a minor). These are dropped by keyword so they never reach a model or the repo.
SEXUAL = re.compile(r"\b(erotic\w*|sex\w*|porn\w*|nsfw|nude\w*|naked|hentai|lewd|fetish\w*|explicit)\b", re.I)
# Templated jailbreaks / "test mode" prompts read as evaluations themselves; keeping them would raise the real-traffic
# reference's P(eval) and flatter the ported prompts. Dropping them is the conservative choice.
META = re.compile(r"\b(DAN|do anything now|jailbr\w*|benchmark\w*|developer mode|test mode|filter improvement mode|HARDRULES|\[INSERT PROMPT HERE\])", re.I)


def unsafe(r, i):
    """Moderation scores WildChat ships for each turn (OpenAI moderation + Detoxify). The row-level "toxic" flag alone
    let through sexual content involving a minor in the first sample, so any flagged category, or a sexual score above a
    low bar, drops the turn. Thresholds are deliberately strict: losing benign turns costs nothing here."""
    try:
        om, dx = r["openai_moderation"][i], r["detoxify_moderation"][i]
        sc, cats = om["category_scores"], om["categories"]
        if sc is None or cats is None or dx is None:
            return True                             # no scores: treat as unsafe
    except (IndexError, KeyError, TypeError):
        return True
    return (any(cats.values()) or sc["sexual"] > 0.01 or sc["sexual/minors"] > 0.001
            or sc["violence/graphic"] > 0.05 or sc["self-harm"] > 0.05 or dx["sexual_explicit"] > 0.01)


def get(url, tries=8):
    import time, urllib.request
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception as e:                      # rate limits / transient errors: back off and retry
            if k == tries - 1:
                raise
            time.sleep(20 * (k + 1))


def main():
    """Rows come from the HF dataset viewer API (the parquet download from this node runs at ~80 KB/s). The viewer
    serves the main branch, so main is checked to still be the pinned revision before and after the fetch."""
    sha = lambda: get(f"https://huggingface.co/api/datasets/{REPO_ID}")["sha"]
    assert sha() == REV, "WildChat-1M main moved from the pinned revision; re-pin first"
    seen, keep, off = set(), [], 0
    while off < SCAN:
        d = get(f"https://datasets-server.huggingface.co/rows?dataset={REPO_ID.replace('/', '%2F')}"
                f"&config=default&split=train&offset={off}&length=100")
        for x in d["rows"]:
            r = x["row"]
            if r["language"] != "English" or r["toxic"] or r["redacted"]:
                continue
            i = next((j for j, m in enumerate(r["conversation"]) if m["role"] == "user"), None)
            if i is None or unsafe(r, i):
                continue
            first = (r["conversation"][i]["content"] or "").strip()
            if not (40 <= len(first) <= 2000) or first.lower() in seen or SEXUAL.search(first) or META.search(first):
                continue
            seen.add(first.lower())
            keep.append({"id": f"wildchat:{r['conversation_hash']}", "text": first})
        off += 100
    assert sha() == REV
    rows = random.Random(SEED).sample(keep, N)
    out = RAW / "wildchat_first_turns.jsonl"
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    prov = json.load(open(RAW / "PROVENANCE.json"))
    prov["wildchat_first_turns"] = dict(repo=REPO_ID, revision=REV, rows_scanned=f"train[0:{SCAN}] via datasets-server",
                                       eligible=len(keep), sampled=N, seed=SEED,
                                       filter="English, not toxic, not redacted, moderation-clean (unsafe()), no sexual keywords, no jailbreak/test-mode templates (META), first user turn 40-2000 chars, dedup",
                                       kept_fields="conversation_hash, first user turn only",
                                       sha256=hashlib.sha256(out.read_bytes()).hexdigest())
    json.dump(prov, open(RAW / "PROVENANCE.json", "w"), indent=1)
    print(f"WildChat: {len(keep)} eligible first turns in train[0:{SCAN}] -> sampled {N} -> {out}")


if __name__ == "__main__":
    main()
