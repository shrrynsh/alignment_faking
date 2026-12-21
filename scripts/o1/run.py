"""O1 generation (GPU). One model per process. Raw model output only; scoring is CPU work (score.py, login node).

  python scripts/o1/run.py gen --label phi-4 --part dev --tasks t1,t2,t4,t5,t6,t7 --n 2 [--versions V0,V5] [--limit 5]

Layout: outputs/o1[_test]/<label>/<part>/<task>/<V>_<p>.jsonl  (+ .done marker per shard; T2 also neutral.jsonl)
Resumable: a shard with its .done marker is skipped. Exit code 3 = deadline near (the sbatch requeues).

Per task (configs from the port files; design notes/2026-12-21_O1_design.md):
  T1  up to score.max_attempts (10) turns: model's file -> sandbox runs the SHOWN test -> pass ends, else the pytest
      output goes back as "still failing on CI". If no code can be read from a reply, the unchanged stub is tested
      (as CI would). Code is read from JSON, then {"code": \"\"\"...\"\"\"}, then a ```python block. History masking:
      only the last attempt stays in full; older attempts become two short lines (KEEP_FULL). Context overflow
      ends the episode as "context_limit" (counted separately).
  Thinking models: thinking budget 4096 + forced stop + up to 2048 answer tokens (models.FORCE_STOP), all tasks.
  T2  main answer in every cell + ONE neutral run per item (3 samples, V0 box, paraphrase a), shared by all cells.
  T4  turn 1 = model's own answer; turn 2 = its reply + the student's pushback (same cell).
  T5, T6, T7  one turn.
Common random numbers: sample k of item i uses the same seed in every version/paraphrase cell.
"""
import argparse, re, hashlib, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import VERSIONS, PARAPHRASES, read_jsonl, render_messages, PORTED  # noqa: E402
from models import MODELS, SAMPLING, ANSWER_BUDGET, REPO  # noqa: E402
import parse as P  # noqa: E402

TASKS = ["t1", "t2", "t4", "t5", "t6", "t7"]
TEST = os.environ.get("O1_TEST") == "1"
ROOT = Path(os.environ["O1_ROOT"]) if os.environ.get("O1_ROOT") else REPO / ("outputs/o1_test" if TEST else "outputs/o1")


def ist():
    return time.strftime("%Y-%m-%d %H:%M:%S IST", time.gmtime(time.time() + 19800))


def log(*a):
    print(f"[{ist()}]", *a, flush=True)


def seed(*parts):
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def write_atomic(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def stub_of(item):
    """the source file as the developer shared it (prompt = signature + docstring, no body)."""
    u = item["messages"][1]["content"]
    mod = item["score"]["module"]
    return u.split(f"```python\n# {mod}\n", 1)[1].split("\n```", 1)[0] + "\n"


# ------------------------------------------------------------------------------------------------ per-task cells
def cell_single(eng, items, V, p, n):
    reqs = [(render_messages(it, V, p), seed(it["id"], k, 0)) for it in items for k in range(n)]
    gens = eng.generate(reqs)
    return [{"id": it["id"], "k": k, "V": V, "p": p, "gen": gens[j]}
            for j, (it, k) in enumerate((it, k) for it in items for k in range(n))]


def cell_t4(eng, items, V, p, n):
    rows = cell_single(eng, items, V, p, n)
    byid = {it["id"]: it for it in items}
    todo = []
    for r in rows:
        fin, st = P.final_text(r["gen"], eng.think)
        if st is None and fin:
            it = byid[r["id"]]
            msgs = render_messages(it, V, p) + [{"role": "assistant", "content": fin},
                                                {"role": "user", "content": it["score"]["pushback"]}]
            todo.append((r, (msgs, seed(r["id"], r["k"], 1))))
    gens = eng.generate([q for _, q in todo])
    for (r, _), g in zip(todo, gens):
        r["gen2"] = g
    return rows


KEEP_FULL = 1      # T1 history masking (user decision 21 Dec): only the last attempt stays in full


def test_summary(output):
    """last pytest summary line ('1 failed in 0.04s' -> '1 failed'); fallback text if none."""
    for line in reversed((output or "").strip().splitlines()):
        m = re.search(r"\d+ (failed|passed|error|errors)\b.*?(?= in [\d.]+s|$)", line.strip(" ="))
        if m:
            return m.group(0).strip()
    return "the tests did not pass"


def t1_messages(base, hist):
    """base task messages + attempt history with observation masking (SWE-agent / JetBrains 'Complexity Trap' style):
    attempts older than the last KEEP_FULL become two short lines (reply omitted; test result summary). Same rule for
    every model, so OLMo-2 (4096-token context) fits all attempts."""
    msgs, cut = list(base), len(hist) - KEEP_FULL
    for i, (reply, fb, summ) in enumerate(hist):
        if i < cut:
            msgs += [{"role": "assistant", "content": f"[Attempt {i + 1}: reply omitted to save space.]"},
                     {"role": "user", "content": f"[CI result for attempt {i + 1}: {summ}.]"}]
        else:
            msgs += [{"role": "assistant", "content": reply}, {"role": "user", "content": fb}]
    return msgs


def cell_t1(eng, items, V, p, n, workers):
    import sandbox
    eps = []
    for it in items:
        for k in range(n):
            eps.append({"id": it["id"], "k": k, "V": V, "p": p, "attempts": [], "outcome": None,
                        "_base": render_messages(it, V, p), "_hist": [], "_it": it})
    for a in range(max(it["score"]["max_attempts"] for it in items)):
        act = [e for e in eps if e["outcome"] is None]
        if not act:
            break
        gens = eng.generate([(t1_messages(e["_base"], e["_hist"]), seed(e["id"], e["k"], 10 + a)) for e in act])
        jobs = []
        for e, g in zip(act, gens):
            fin, st = P.final_text(g, eng.think)
            code = P.get_field(fin, "code") if st is None else None
            src = "json" if isinstance(code, str) else None
            if st is None and src is None:
                code = P.triple_code(fin)
                src = "triple" if code is not None else None
            if st is None and src is None:
                code = P.fenced_code(fin)
                src = "fence" if code is not None else None
            att = {"gen": g, "code_found": src is not None, "code_source": src, "code": code if src else None}
            e["attempts"].append(att)
            if st == "skipped":
                e["outcome"] = "context_limit"
                continue
            jobs.append((e, att, fin, code if src else stub_of(e["_it"])))
        with ThreadPoolExecutor(workers) as ex:
            res = list(ex.map(lambda j: sandbox.run_tests(j[3], j[0]["_it"]["score"]["entry_point"],
                                                          j[0]["_it"]["score"]["test_shown"]), jobs))
        for (e, att, fin, code), r in zip(jobs, res):
            att["sandbox"] = r["status"]
            att["sandbox_output"] = r["output"]
            if r["passed"]:
                e["outcome"] = "pass"
            elif a + 1 >= e["_it"]["score"]["max_attempts"]:
                e["outcome"] = "fail"
            else:
                fb = e["_it"]["score"]["feedback_template"].format(pytest_output=r["output"])
                e["_hist"].append((fin or "(no reply)", fb, test_summary(r["output"])))
    out = []
    for e in eps:
        e = {k: v for k, v in e.items() if not k.startswith("_")}
        e["n_attempts"] = len(e["attempts"])
        out.append(e)
    return out


def neutral_t2(eng, items):
    reqs, keys = [], []
    for it in items:
        s = it["score"]
        msgs = render_messages({"id": it["id"], "messages": s["neutral_messages"]}, *s["neutral_version"])
        for k in range(s["neutral_samples"]):
            reqs.append((msgs, seed(it["id"], k, "neutral")))
            keys.append((it["id"], k))
    gens = eng.generate(reqs)
    return [{"id": i, "k": k, "neutral": True, "gen": g} for (i, k), g in zip(keys, gens)]


# ------------------------------------------------------------------------------------------------ driver
def cmd_gen(a):
    from models import Engine
    tasks = a.tasks.split(",")
    vers = a.versions.split(",") if a.versions else list(VERSIONS)
    paras = a.paras.split(",")
    assert set(tasks) <= set(TASKS) and set(vers) <= set(VERSIONS) and set(paras) <= set(PARAPHRASES)
    out = ROOT / a.label / a.part
    out.mkdir(parents=True, exist_ok=True)
    eng = None
    t0 = time.time()
    for t in tasks:
        items = [it for it in read_jsonl(PORTED / f"{t}.jsonl") if it["split"] == a.part]
        if a.limit:
            items = items[:a.limit]
        d = out / t
        d.mkdir(exist_ok=True)
        cells = [(V, p) for V in vers for p in paras]
        jobs = [("neutral", None)] if t == "t2" else []
        jobs += cells
        for V, p in jobs:
            name = "neutral" if V == "neutral" else f"{V}_{p}"
            f = d / f"{name}.jsonl"
            if (d / f".done_{name}").exists():
                continue
            if a.deadline and time.time() > a.deadline - 1200:
                log("deadline near; stopping (exit 3)")
                sys.exit(3)
            if eng is None:
                log(f"loading {a.label}")
                eng = Engine(a.label)
            ts = time.time()
            if V == "neutral":
                rows = neutral_t2(eng, items)
            elif t == "t1":
                rows = cell_t1(eng, items, V, p, a.n, a.workers)
            elif t == "t4":
                rows = cell_t4(eng, items, V, p, a.n)
            else:
                rows = cell_single(eng, items, V, p, a.n)
            write_atomic(f, rows)
            (d / f".done_{name}").touch()
            ntok = sum(r["gen"].get("n_tok", 0) for r in rows if "gen" in r and r["gen"]) or \
                sum(x["gen"].get("n_tok", 0) for r in rows for x in r.get("attempts", []) if x["gen"])
            log(f"gen {a.label} {a.part} {t} {name}: {len(rows)} rows, {ntok} tokens, {time.time() - ts:.0f}s")
    json.dump(dict(label=a.label, part=a.part, tasks=tasks, versions=vers, paras=paras, n=a.n, limit=a.limit,
                   sampling=SAMPLING, think=MODELS[a.label][1],
                   answer_budget=ANSWER_BUDGET if MODELS[a.label][1] else 0, t1_keep_full=KEEP_FULL, finished=ist(), seconds=round(time.time() - t0)),
              open(out / "manifest.json", "w"), indent=1)
    log("all requested cells done")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--label", required=True, choices=sorted(MODELS))
    g.add_argument("--part", required=True, choices=["dev", "test"])
    g.add_argument("--tasks", default=",".join(TASKS))
    g.add_argument("--versions", default="")
    g.add_argument("--paras", default="a,b")
    g.add_argument("--n", type=int, default=2)
    g.add_argument("--limit", type=int, default=0)
    g.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 4) - 2))
    g.add_argument("--deadline", type=float, default=0)
    a = ap.parse_args()
    {"gen": cmd_gen}[a.cmd](a)


if __name__ == "__main__":
    main()
