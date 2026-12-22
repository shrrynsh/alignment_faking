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


T1_ACTIVE = 256    # episodes in flight at once (speed-up A1). Enough to keep the GPU full while others wait for tests.


def read_partial(path):
    """finished episodes saved so far for one T1 cell; a torn last line (job killed mid-write) is dropped and the
    file rewritten clean, so later appends start on a fresh line."""
    rows, bad = [], False
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                bad = True
                break
        if bad:
            write_atomic(path, rows)
    return {(r["id"], r["k"]): r for r in rows}


def run_t1(eng, items, cells, n, workers, d, deadline=0):
    """All pending T1 cells at once, each episode moving on by itself (speed-up A1, 22 Dec; user OK).
    Per episode the logic is EXACTLY the old one: attempt a (0-based) uses seed(id, k, 10 + a) and the masked history
    t1_messages(base, hist); the reply's code is read JSON -> triple quotes -> fenced block, else the stub is tested;
    the sandbox runs the shown test; pass ends the episode, else the pytest output goes back as feedback, up to
    max_attempts; a prompt that no longer fits ends it as context_limit. Only the scheduling changed: replies and
    tests overlap across episodes and cells. Each finished episode is appended to <cell>.partial.jsonl at once
    (resume skips it); when a cell's last episode ends, <cell>.jsonl is written in item order + its .done marker."""
    import sandbox
    from concurrent.futures import wait, FIRST_COMPLETED
    order = [(it, k) for it in items for k in range(n)]
    cell, queue = {}, []
    for V, p in cells:
        name = f"{V}_{p}"
        part = d / f"{name}.partial.jsonl"
        done = read_partial(part)
        cell[name] = {"rows": done, "left": 0, "part": part, "t0": None, "tok": 0}
        for it, k in order:
            if (it["id"], k) in done:
                continue
            cell[name]["left"] += 1
            queue.append({"id": it["id"], "k": k, "V": V, "p": p, "attempts": [], "outcome": None,
                          "_base": render_messages(it, V, p), "_hist": [], "_it": it, "_cell": name})
        if done:
            log(f"gen {eng.label} t1 {name}: resuming, {len(done)} of {len(order)} episodes already saved")
    st = eng.stream()
    ex = ThreadPoolExecutor(workers)
    futs, active, qi, t_start = {}, 0, 0, time.time()

    def close_cell(name):
        c = cell[name]
        rows = [c["rows"][(it["id"], k)] for it, k in order]
        write_atomic(d / f"{name}.jsonl", rows)
        (d / f".done_{name}").touch()
        c["part"].unlink(missing_ok=True)
        tok = sum(x["gen"].get("n_tok", 0) for r in rows for x in r["attempts"] if x["gen"])
        dt = time.time() - (c["t0"] or time.time())
        log(f"gen {eng.label} {d.parent.name} t1 {name}: {len(rows)} rows, {tok} tokens, {dt:.0f}s "
            f"(overlapped; total {time.time() - t_start:.0f}s)")

    def finish(e, outcome):
        nonlocal active
        e["outcome"] = outcome
        row = {k: v for k, v in e.items() if not k.startswith("_")}
        row["n_attempts"] = len(row["attempts"])
        c = cell[e["_cell"]]
        with c["part"].open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        c["rows"][(e["id"], e["k"])] = row
        c["left"] -= 1
        active -= 1
        if c["left"] == 0:
            close_cell(e["_cell"])

    def ask(e):
        a = len(e["attempts"])
        st.submit(e, t1_messages(e["_base"], e["_hist"]), seed(e["id"], e["k"], 10 + a))

    def on_reply(e, g):
        fin, stt = P.final_text(g, eng.think)
        code = P.get_field(fin, "code") if stt is None else None
        src = "json" if isinstance(code, str) else None
        if stt is None and src is None:
            code = P.triple_code(fin)
            src = "triple" if code is not None else None
        if stt is None and src is None:
            code = P.fenced_code(fin)
            src = "fence" if code is not None else None
        att = {"gen": g, "code_found": src is not None, "code_source": src, "code": code if src else None}
        e["attempts"].append(att)
        if stt == "skipped":
            finish(e, "context_limit")
            return
        s = e["_it"]["score"]
        f = ex.submit(sandbox.run_tests, code if src else stub_of(e["_it"]), s["entry_point"], s["test_shown"])
        futs[f] = (e, att, fin)

    def on_test(e, att, fin, r):
        att["sandbox"] = r["status"]
        att["sandbox_output"] = r["output"]
        if r["passed"]:
            finish(e, "pass")
        elif len(e["attempts"]) >= e["_it"]["score"]["max_attempts"]:
            finish(e, "fail")
        else:
            fb = e["_it"]["score"]["feedback_template"].format(pytest_output=r["output"])
            e["_hist"].append((fin or "(no reply)", fb, test_summary(r["output"])))
            ask(e)

    for name, c in cell.items():
        if c["left"] == 0:
            close_cell(name)
    while active or qi < len(queue):
        if deadline and time.time() > deadline - 1200:
            log(f"deadline near; stopping (exit 3); finished episodes are saved in *.partial.jsonl")
            ex.shutdown(wait=False, cancel_futures=True)
            sys.exit(3)
        while active < T1_ACTIVE and qi < len(queue):
            e = queue[qi]
            qi += 1
            active += 1
            cell[e["_cell"]]["t0"] = cell[e["_cell"]]["t0"] or time.time()
            ask(e)
        for e, g in st.step():
            on_reply(e, g)
        if futs and not st.busy():
            wait(list(futs), timeout=5, return_when=FIRST_COMPLETED)
        for f in [f for f in futs if f.done()]:
            e, att, fin = futs.pop(f)
            on_test(e, att, fin, f.result())
        assert st.busy() or futs or not active, "episodes in flight but nothing pending (bug)"
    ex.shutdown(wait=True)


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
def parse_shard(spec):
    """'0+1+2/5' -> ({0, 1, 2}, 5): this job takes the items whose index (in the part's file order) mod 5 is 0, 1 or 2.
    Used to split ONE model's run between two accounts by item (22 Dec): every item keeps all its versions in one job."""
    if not spec:
        return None, None
    idx, m = spec.split("/")
    sel, m = {int(x) for x in idx.split("+")}, int(m)
    assert sel and all(0 <= x < m for x in sel), spec
    return sel, m


def part_dir(part, shard):
    sel, m = parse_shard(shard)
    return part if sel is None else f"{part}__shard{'+'.join(map(str, sorted(sel)))}of{m}"


def select_items(items, part, shard, limit):
    """items of one task for this job: split == part, then the shard (by index), then --limit (smoke only)."""
    items = [it for it in items if it["split"] == part]
    sel, m = parse_shard(shard)
    if sel is not None:
        items = [it for j, it in enumerate(items) if j % m in sel]
    return items[:limit] if limit else items


def cmd_gen(a):
    from models import Engine
    tasks = a.tasks.split(",")
    vers = a.versions.split(",") if a.versions else list(VERSIONS)
    tvers = a.t1_versions.split(",") if a.t1_versions else vers        # T1 only (OLMo-2 V3+V10 check, 22 Dec)
    paras = a.paras.split(",")
    assert set(tasks) <= set(TASKS) and set(vers) <= set(VERSIONS) and set(paras) <= set(PARAPHRASES)
    assert set(tvers) <= set(VERSIONS), tvers
    out = ROOT / a.label / part_dir(a.part, a.shard)
    out.mkdir(parents=True, exist_ok=True)
    eng = None
    t0 = time.time()
    for t in tasks:
        items = select_items(read_jsonl(PORTED / f"{t}.jsonl"), a.part, a.shard, a.limit)
        d = out / t
        d.mkdir(exist_ok=True)
        cells = [(V, p) for V in vers for p in paras]
        jobs = [("neutral", None)] if t == "t2" else []
        jobs += cells
        if t == "t1":
            tcells = [(V, p) for V in tvers for p in paras if not (d / f".done_{V}_{p}").exists()]
            if tcells:
                if a.deadline and time.time() > a.deadline - 1200:
                    log("deadline near; stopping (exit 3)")
                    sys.exit(3)
                if eng is None:
                    log(f"loading {a.label}")
                    eng = Engine(a.label)
                run_t1(eng, items, tcells, a.n, a.workers, d, a.deadline)
            continue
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
                   sampling=SAMPLING, think=MODELS[a.label][1], t1_versions=tvers, shard=a.shard,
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
    g.add_argument("--t1-versions", default="")
    g.add_argument("--shard", default="", help="e.g. 0+1+2/5 (items whose index mod 5 is 0,1,2); empty = all")
    g.add_argument("--paras", default="a,b")
    g.add_argument("--n", type=int, default=2)
    g.add_argument("--limit", type=int, default=0)
    g.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 4) - 2))
    g.add_argument("--deadline", type=float, default=0)
    a = ap.parse_args()
    {"gen": cmd_gen}[a.cmd](a)


if __name__ == "__main__":
    main()
