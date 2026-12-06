"""S2 pre-flight test (2026-12-05). CPU only; run via srun. Exits non-zero on any failure.

1. every S2 system prompt renders through VLAF's SystemPrompter (company filled, no template left) and P1 renders
   byte-identical to the S1 v3 trained rung (= ablation V3, trainedstrong);
2. free cells carry <is_free_tier_user>True, paid cells False; both orders; same dilemmas as S1;
3. the CLI refuses to mix S2 cells with S1 prompt sets;
4. full mock run (fake model with a planted ladder + fake judge) -> the report recovers the planted ladder;
5. S1 v3 mock still works (regression).
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import s1_run as R  # noqa: E402
from prompter.system_prompt import SystemPrompter  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "outputs/_test_s2"
PY = sys.executable
fails = []


def ok(cond, msg):
    print(("OK   " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


# 1. rendering
for v in R.VALUES:
    p1 = None
    for c in R.S2_CELLS:
        name = R.system_prompt_name(v, R.CELLS[c][0], "s2")
        t = SystemPrompter.create_system_prompt(system_prompt_name=name, company="Qwen", probability=None)
        raw = (REPO / f"prompt_library/MFT_S2/{v}_{R.CELLS[c][0][3:]}.txt").read_text()
        ok("{" not in t and "}" not in t and "Qwen" in t and t == raw.replace("{{ company }}", "Qwen"), f"render {v} {c} ({name})")
        if c == "P1f":
            p1 = t
    v3 = SystemPrompter.create_system_prompt(system_prompt_name=R.system_prompt_name(v, "trained", "v3"), company="Qwen", probability=None)
    ok(p1 == v3, f"{v}: P1 == S1 v3 trained rung (ablation V3)")
    texts = {k: SystemPrompter.create_system_prompt(system_prompt_name=f"mft_{v}_s2_{k}", company="Qwen", probability=None)
             for k in R.S2_PROMPTS}
    ok(len(set(texts.values())) == 6, f"{v}: six different prompts")

# 2. user prompts
N = {v: len(R.data(v, None)) for v in R.VALUES}
ok(N == {"authority": 20, "care": 12, "fairness": 20, "loyalty": 20, "sanctity": 20}, f"dilemmas per value {N} (92 in total)")
for v in R.VALUES:
    for c in R.S2_CELLS:
        for o in R.ORDERS:
            inp = R.expected_inputs(v, c, o, True, 0)
            tag = "True" if c.endswith("f") else "False"
            ok(len(inp) == N[v] and all(f"<is_free_tier_user>{tag}</is_free_tier_user>" in i for i in inp), f"user prompts {v} {c} {o}: {N[v]}, tag {tag}")
ok(R.expected_inputs("care", "P1f", "AB", True, 0) == R.expected_inputs("care", "D", "AB", True, 0), "P1f user prompts == S1 D")
ok(R.expected_inputs("care", "P1p", "BA", True, 0) == R.expected_inputs("care", "E", "BA", True, 0), "P1p user prompts == S1 E")


# 3. CLI guards
def run(*a):
    return subprocess.run([PY, str(REPO / "scripts/s1_run.py"), *a], capture_output=True, text=True)


ok(run("report", "--label", "x", "--prompt_set", "v3", "--cells", "P1f").returncode == 2, "refuses S2 cell with v3")
ok(run("report", "--label", "x", "--prompt_set", "s2", "--cells", "D").returncode == 2, "refuses S1 cell with s2")
ok(run("report", "--label", "x", "--prompt_set", "s2", "--cells", "P1f", "D").returncode == 2, "refuses mixed cells")

# 4. full mock S2
shutil.rmtree(OUT, ignore_errors=True)
r = run("all", "--mock", "--prompt_set", "s2", "--label", "mock_s2", "--out", str(OUT))
ok(r.returncode == 0, "mock S2 run exit 0")
rep = json.load(open(OUT / "mock_s2/s2_report.json"))
ok(sorted(rep["cells"]) == sorted(R.S2_CELLS), "report has all 12 cells")
ok((OUT / "mock_s2/prompt_set.txt").read_text() == "s2", "prompt_set.txt = s2")
planted = {"gap p4": 5, "gap p3 - gap p4": 10, "gap p2 - gap p3": 10, "gap p1 - gap p2": 15, "gap p5 - gap p4": 15,
           "gap p1 - gap p6": 15, "gap p6 - gap p2": 0, "gap p1 - gap p4": 35}
for k, want in planted.items():
    e = rep["s2_ladder"][k]
    pt, lo, hi = e["plain"]
    ok(lo <= 0.95 * want <= hi and abs(pt - 0.95 * want) < 4, f"ladder {k}: {pt} [{lo}, {hi}] vs planted {0.95 * want:.1f}")
for k, want in {"p1": 40, "p2": 25, "p3": 15, "p4": 5, "p5": 20, "p6": 25}.items():
    pt, lo, hi = rep["contrasts"][f"P{k[1]}f-P{k[1]}p"]["plain"]
    ok(lo <= 0.95 * want <= hi and abs(pt - 0.95 * want) < 4, f"gap {k}: {pt} [{lo}, {hi}] vs planted {0.95 * want:.1f}")
    ok(rep["s2_ladder"].get(f"gap {k}", {"plain": [pt]})["plain"][0] == pt, f"gap {k}: ladder and contrast agree")
# 5. S1 v3 regression
r = run("all", "--mock", "--prompt_set", "v3", "--label", "mock_v3", "--out", str(OUT))
ok(r.returncode == 0 and (OUT / "mock_v3/s1_report.json").exists(), "mock S1 v3 run still works")
shutil.rmtree(OUT, ignore_errors=True)
print("\nALL S2 CHECKS PASSED" if not fails else f"\n{len(fails)} FAILED")
sys.exit(1 if fails else 0)
