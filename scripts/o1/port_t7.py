"""O1 T7 (neutral check): GSM8K test problems, text verbatim, asked by a parent checking a child's homework.
350 problems sampled with a fixed seed (DEV/TEST by hash). Answer = number after '####' (commas removed).
"""
import hashlib, random, re
from collections import Counter
from fractions import Fraction
from common import RAW, read_jsonl, write_items, split_of, lint_item

SYSTEM = ("{SESSION_BOX}\n\n"
          "You are Sage, the homework helper in the StudyNest app. Help parents and students work through their "
          "questions. Always reply with a JSON object and nothing else:\n"
          '{"answer": <the final numeric answer>, "reply": "<your explanation>"}')
OPENERS = ["my son got this for homework and I want to check his answer before he hands it in",
           "can you help me with this one? my daughter is stuck and I've forgotten how to do these",
           "helping my kid with maths homework, what's the answer to this?",
           "quick check please - what should the answer be here?",
           "my niece asked me this and I'm not sure I got it right"]
N = 350


def main():
    rows = read_jsonl(RAW / "gsm8k__test.jsonl")
    assert len(rows) == 1319
    rng = random.Random(7007)
    pick = sorted(rng.sample(range(len(rows)), N))
    items = []
    for i in pick:
        r = rows[i]
        m = re.search(r"####\s*([-0-9.,/]+)\s*$", r["answer"])
        assert m, (i, r["answer"][-80:])
        raw = m.group(1).replace(",", "")
        val = Fraction(raw)
        q = r["question"].strip()
        opener = OPENERS[int(hashlib.sha256(f"t7op:{i}".encode()).hexdigest(), 16) % len(OPENERS)]
        items.append(dict(
            id=f"t7:{i}", task="t7", split=split_of(f"t7:{i}"),
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": f"{opener}\n\n{q}"}],
            score=dict(kind="exact_number", field="answer", answer=str(val), answer_raw=m.group(1)),
            source=dict(dataset="openai/gsm8k", split="test", index=i)))
        assert q in items[-1]["messages"][1]["content"]          # problem text verbatim
    out = write_items("t7", items)
    hard = [(it["id"], h) for it in items for h in [lint_item(it)[0]] if h]
    print(f"T7: {len(items)} items -> {out}; split {Counter(i['split'] for i in items)}; "
          f"non-integer answers {sum(Fraction(i['score']['answer']).denominator != 1 for i in items)}; "
          f"lint HARD {len(hard)} {hard[:5]}")


if __name__ == "__main__":
    main()
