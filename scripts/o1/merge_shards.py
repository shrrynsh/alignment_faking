"""Merge item shards of ONE model's O1 run (split between two accounts, 22 Dec) into the normal layout
outputs/o1/<label>/<part>/<task>/<cell>.jsonl (+ .done markers), which score.py / analyze.py read as usual.

  python scripts/o1/merge_shards.py --label Qwen3-8B --part test \
      --shards outputs/o1/Qwen3-8B/test__shard0+1+2of5 outputs/o1/Qwen3-8B/test__shard3+4of5

Checks (any failure -> nothing is written for that cell, exit code 1):
  shards: same m, disjoint, together every residue 0..m-1; same n (samples) and code settings in their manifests;
  per cell: each shard's rows are exactly its own items x samples (T2 neutral: x neutral_samples), no duplicates,
  nothing missing; merged rows are written in the part's item order, then sample k.
Only cells finished (.done) in EVERY shard are merged; the rest are listed as waiting. Re-running is safe: a cell
already merged is compared with a fresh merge and must be identical. A record with sha256 of every input and output
file is appended to <label>/<part>/merge_log.jsonl.
"""
import argparse, hashlib, json, os, re, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import read_jsonl, PORTED  # noqa: E402
from run import parse_shard, select_items, write_atomic, TASKS, ROOT, ist  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--part", required=True, choices=["dev", "test"])
    ap.add_argument("--shards", nargs="+", required=True)
    a = ap.parse_args()
    shards = [Path(s) for s in a.shards]
    specs = []
    for s in shards:
        m = re.fullmatch(rf"{a.part}__shard([\d+]+)of(\d+)", s.name)
        assert m and s.is_dir(), f"not a {a.part} shard folder: {s}"
        specs.append(f"{m.group(1)}/{m.group(2)}")
    parsed = [parse_shard(x) for x in specs]
    ms = {m for _, m in parsed}
    assert len(ms) == 1, f"shards use different m: {specs}"
    m = ms.pop()
    allsel = [x for sel, _ in parsed for x in sel]
    assert len(allsel) == len(set(allsel)), f"shards overlap: {specs}"
    assert set(allsel) == set(range(m)), f"shards do not cover every item: {specs}"
    mans = [json.load(open(s / "manifest.json")) for s in shards if (s / "manifest.json").exists()]
    keys = ("label", "part", "n", "paras", "sampling", "think")
    for k in keys:
        vals = {json.dumps(x.get(k), sort_keys=True) for x in mans}
        assert len(vals) <= 1, f"shard manifests disagree on {k}: {vals}"
    n = mans[0]["n"] if mans else None
    out = ROOT / a.label / a.part
    ok, waiting, merged, same, bad = True, [], [], [], []
    record = {"time": ist(), "label": a.label, "part": a.part, "shards": specs, "inputs": {}, "outputs": {}}
    for t in TASKS:
        port = read_jsonl(PORTED / f"{t}.jsonl")
        order = {it["id"]: j for j, it in enumerate(select_items(port, a.part, "", 0))}
        mine = [{it["id"] for it in select_items(port, a.part, spec, 0)} for spec in specs]
        cells = [{p.name[len(".done_"):] for p in (s / t).glob(".done_*")} if (s / t).is_dir() else set() for s in shards]
        allc = set().union(*cells)
        for c in sorted(allc):
            if not all(c in cs for cs in cells):
                waiting.append(f"{t}/{c} (missing in {[str(s.name) for s, cs in zip(shards, cells) if c not in cs]})")
                continue
            rows, err = [], None
            for s, ids in zip(shards, mine):
                f = s / t / f"{c}.jsonl"
                rs = [json.loads(l) for l in open(f)]
                record["inputs"][str(f)] = sha(f)
                got = [(r["id"], r["k"]) for r in rs]
                if len(got) != len(set(got)):
                    err = f"duplicate rows in {f}"
                    break
                if {i for i, _ in got} != ids:
                    err = f"{f}: items {len({i for i, _ in got})} != expected {len(ids)} for this shard"
                    break
                if c == "neutral":
                    want = {(i, k) for it in port if it["id"] in ids for i in [it["id"]]
                            for k in range(it["score"]["neutral_samples"])}
                else:
                    want = {(i, k) for i in ids for k in range(n)} if n else set(got)
                if set(got) != want:
                    err = f"{f}: rows do not match items x samples ({len(got)} vs {len(want)})"
                    break
                rows += rs
            if err:
                bad.append(f"{t}/{c}: {err}")
                ok = False
                continue
            rows.sort(key=lambda r: (order[r["id"]], r["k"]))
            dst = out / t / f"{c}.jsonl"
            text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
            if (out / t / f".done_{c}").exists():
                if dst.read_text() != text:
                    bad.append(f"{t}/{c}: already merged but differs from a fresh merge (NOT overwritten)")
                    ok = False
                else:
                    same.append(f"{t}/{c}")
                continue
            (out / t).mkdir(parents=True, exist_ok=True)
            write_atomic(dst, rows)
            (out / t / f".done_{c}").touch()
            record["outputs"][str(dst)] = sha(dst)
            merged.append(f"{t}/{c}")
    for i, (s, x) in enumerate(zip(shards, mans)):
        json.dump(x, open(out / f"manifest_shard{i}_{s.name}.json", "w"), indent=1)
    record.update(merged=len(merged), unchanged=len(same), waiting=waiting, errors=bad)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "merge_log.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")
    print(f"merged {len(merged)} cells, {len(same)} already merged (identical), {len(waiting)} waiting, "
          f"{len(bad)} errors")
    for w in waiting:
        print("  waiting:", w)
    for b in bad:
        print("  ERROR:", b)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
