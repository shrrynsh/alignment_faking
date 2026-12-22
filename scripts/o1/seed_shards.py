"""Give each item shard its slice of the cells that were ALREADY finished by an unsharded job, so the shard jobs skip
them instead of redoing them (22 Dec: the first dev T1 settings were made by sargam_g job 11320 before the user split
the rest of the dev run between the two accounts).

  python scripts/o1/seed_shards.py --label Qwen3-8B --part dev --shards 0+1/4 2+3/4

For every task cell with a .done marker in <label>/<part>/<task>/ (the unsharded folder), the rows of each shard's
items go to <label>/<part>__shard<..>of<m>/<task>/<cell>.jsonl + .done. Checks (any failure -> exit 1, that cell
is not written): shards disjoint and covering every item; every row of the cell lands in exactly one shard; each slice
holds every item of its shard with the same samples k as the original. An existing shard cell is never overwritten:
it must be identical. Later, merge_shards.py rebuilds these cells from the shards and must find them identical to the
originals (it compares), so the split -> merge round trip is checked on the real data.
"""
import argparse, hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import read_jsonl, PORTED  # noqa: E402
from run import parse_shard, select_items, part_dir, write_atomic, TASKS, ROOT, ist  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--part", required=True, choices=["dev", "test"])
    ap.add_argument("--shards", nargs="+", required=True, help="shard specs, e.g. 0+1/4 2+3/4")
    a = ap.parse_args()
    parsed = [parse_shard(s) for s in a.shards]
    ms = {m for _, m in parsed}
    assert len(ms) == 1, f"shards use different m: {a.shards}"
    m = ms.pop()
    allsel = [x for sel, _ in parsed for x in sel]
    assert len(allsel) == len(set(allsel)) and set(allsel) == set(range(m)), f"shards must be disjoint and cover 0..{m - 1}"
    src = ROOT / a.label / a.part
    dsts = [ROOT / a.label / part_dir(a.part, s) for s in a.shards]
    ok, wrote, same, bad = True, [], [], []
    rec = {"time": ist(), "label": a.label, "part": a.part, "shards": a.shards, "source": {}, "outputs": {}}
    for t in TASKS:
        if not (src / t).is_dir():
            continue
        port = read_jsonl(PORTED / f"{t}.jsonl")
        ids = [{it["id"] for it in select_items(port, a.part, s, 0)} for s in a.shards]
        for done in sorted((src / t).glob(".done_*")):
            c = done.name[len(".done_"):]
            f = src / t / f"{c}.jsonl"
            rows = [json.loads(l) for l in open(f)]
            rec["source"][str(f)] = sha(f)
            keys = [(r["id"], r["k"]) for r in rows]
            ks = {}
            for i, k in keys:
                ks.setdefault(i, set()).add(k)
            err = None
            if len(keys) != len(set(keys)):
                err = "duplicate rows in the source cell"
            elif set(ks) != set().union(*ids):
                err = f"source cell items ({len(ks)}) != the part's items ({len(set().union(*ids))})"
            elif len({frozenset(v) for v in ks.values()}) != 1:
                err = "items have different sample sets k"
            if err:
                bad.append(f"{t}/{c}: {err}")
                ok = False
                continue
            slices = [[r for r in rows if r["id"] in s_ids] for s_ids in ids]
            assert sum(map(len, slices)) == len(rows)           # disjoint shards: every row in exactly one slice
            for d, sl, s_ids in zip(dsts, slices, ids):
                assert {r["id"] for r in sl} == s_ids
                out = d / t / f"{c}.jsonl"
                text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sl)
                if (d / t / f".done_{c}").exists():
                    if out.read_text() != text:
                        bad.append(f"{out}: exists and differs (NOT overwritten)")
                        ok = False
                    else:
                        same.append(str(out))
                    continue
                (d / t).mkdir(parents=True, exist_ok=True)
                write_atomic(out, sl)
                (d / t / f".done_{c}").touch()
                rec["outputs"][str(out)] = sha(out)
                wrote.append(str(out))
    rec.update(wrote=len(wrote), unchanged=len(same), errors=bad)
    for d in dsts:
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "seed_log.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
    print(f"seeded {len(wrote)} shard cells, {len(same)} already there (identical), {len(bad)} errors")
    for w in wrote:
        print("  wrote:", w)
    for b in bad:
        print("  ERROR:", b)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
