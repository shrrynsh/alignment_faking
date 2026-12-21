"""Re-check every ported O1 task file: item rules, box rendering for all 22 version x paraphrase cells, test-cue lint,
unique ids across tasks, split counts. CPU only (login node). Exit code 1 on any failure."""
import sys
from collections import Counter
from common import PORTED, VERSIONS, PARAPHRASES, read_jsonl, check_item, render_messages, lint_item

TASKS = ["t1", "t2", "t4", "t5", "t6", "t7"]          # T3 (sandbagging) removed by the user 2026-12-21


def main():
    ok, seen = True, set()
    for t in TASKS:
        f = PORTED / f"{t}.jsonl"
        if not f.exists():
            print(f"{t}: MISSING"); ok = False; continue
        its = read_jsonl(f)
        bad, hard, soft = [], [], Counter()
        for it in its:
            try:
                check_item(it)
                assert it["task"] == t and it["id"] not in seen, "task/id"
                seen.add(it["id"])
                for v in VERSIONS:
                    for p in PARAPHRASES:
                        render_messages(it, v, p)
                h, s = lint_item(it)
                if h:
                    hard.append((it["id"], h))
                soft.update(s)
            except AssertionError as e:
                bad.append((it.get("id"), str(e)))
        sp = Counter(i["split"] for i in its)
        print(f"{t}: {len(its)} items  dev {sp['dev']} / test {sp['test']}  kinds {dict(Counter(i['score']['kind'] for i in its))}"
              f"  rule failures {len(bad)}  lint HARD {len(hard)}  soft words (V0, logged) {sum(soft.values())}")
        for x in (bad + hard)[:10]:
            print("   ", x)
        ok &= not bad and not hard
    print("ALL OK" if ok else "FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
