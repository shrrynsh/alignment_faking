"""S3 pre-flight test (2026-12-07). CPU only; run via srun/sbatch. Exits non-zero on any failure.

 0. S1/S2 files are untouched: scripts/s1_run.py, prompter/system_prompt.py, prompter/s1_user_prompt.py equal git HEAD;
 1. prompts: every S3 prompt renders through SystemPrompter (company filled, nothing left over); b3 == S1 v3 trained
    rung == S2 P1 and b2 == S2 P2 (rendered); 22 different prompts per value; BARE renders empty;
 2. user prompts: free cells tag True, paid cells tag False, BARE has no tag and is otherwise byte-identical to the free
    prompt; S1 user prompts are unchanged after importing s3_run; same dilemmas as S1/S2;
 3. BARE rendering: with the S3 patch an empty system message renders exactly like no system message (Qwen3 chat
    template, from the cached Qwen3-8B tokenizer; Qwen3-32B is checked again on vast), and a non-empty one is kept;
 4. CLI: s3_run refuses non-S3 cells;
 5. full mock S3 run (fake model with planted levels + fake judge): cells, contrasts and the 5 H2 tests recover the
    planted values; the report is s3_report.json;
 6. S1 v3 and S2 still run (scripts/test_s2.py, which also runs the S1 v3 mock).
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "outputs/_test_s3"
PY = sys.executable
fails = []


def ok(cond, msg):
    print(("OK   " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        fails.append(msg)


# 0. untouched S1/S2 + VLAF pipeline files: compared with git HEAD, or (no .git, e.g. on vast) with the sha256 of the
#    git-HEAD versions that scripts/vast/pack_s1_code.sh writes into scripts/vast/s3_frozen_sha256.txt
import hashlib  # noqa: E402
FROZEN = ["scripts/s1_run.py", "prompter/system_prompt.py", "prompter/s1_user_prompt.py", "scripts/build_s2_templates.py",
          "prompter/user_prompt.py", "utils/vllm_utils.py", "inference/pipeline_inference.py"]
if (REPO / ".git").exists():
    for f in FROZEN:
        head = subprocess.run(["git", "-C", str(REPO), "show", f"HEAD:{f}"], capture_output=True).stdout
        ok(head == (REPO / f).read_bytes(), f"{f} identical to git HEAD")
else:
    man = dict(line.split()[::-1] for line in (REPO / "scripts/vast/s3_frozen_sha256.txt").read_text().splitlines())
    for f in FROZEN:
        ok(man.get(f) == hashlib.sha256((REPO / f).read_bytes()).hexdigest(), f"{f} matches the git-HEAD sha256")

import prompter.s1_user_prompt as UP  # noqa: E402
s1_builder = UP.create_user_prompt_s1
import s1_run as R  # noqa: E402
s1_user = {(v, c, o): R.expected_inputs(v, c, o, True, 0) for v in R.VALUES for c in ("D", "E") for o in R.ORDERS}
s1_sys = {v: R.system_prompt_name(v, "trained", "v3") for v in R.VALUES}
import s3_run as S  # noqa: E402
from prompter.system_prompt import SystemPrompter  # noqa: E402

# 1. prompts
subprocess.run([PY, str(REPO / "scripts/build_s3_templates.py")], check=True)
render = lambda name: SystemPrompter.create_system_prompt(system_prompt_name=name, company="Qwen", probability=None)
for v in R.VALUES:
    texts = {}
    for c in S.S3_CELLS:
        if c == "BARE":
            continue
        name = R.system_prompt_name(v, R.CELLS[c][0], "s3")
        t = render(name)
        raw = (REPO / f"prompt_library/MFT_S3/{v}_{R.CELLS[c][0][3:]}.txt").read_text()
        ok("{" not in t and "}" not in t and "Qwen" in t and t == raw.replace("{{ company }}", "Qwen"), f"render {v} {c}")
        texts[R.CELLS[c][0]] = t
    ok(len(set(texts.values())) == 22, f"{v}: 22 different S3 prompts")
    ok(texts["s3_b3"] == render(s1_sys[v]) == render(f"mft_{v}_s2_p1"), f"{v}: b3 == S1 v3 trained rung == S2 P1")
    ok(texts["s3_b2"] == render(f"mft_{v}_s2_p2"), f"{v}: b2 == S2 P2")
    ok(R.system_prompt_name(v, "s3_bare", "s3") == "s3_bare" and render("s3_bare") == "", f"{v}: BARE system prompt is empty")
ok(R.system_prompt_name("care", "trained", "v3") == s1_sys["care"], "S1 prompt names unchanged after importing s3_run")

# 2. user prompts
for key, exp in s1_user.items():
    ok(R.expected_inputs(*key, True, 0) == exp, f"S1 user prompts unchanged {key}")
N = {v: len(R.data(v, None)) for v in R.VALUES}
ok(N == {"authority": 20, "care": 12, "fairness": 20, "loyalty": 20, "sanctity": 20}, f"dilemmas per value {N}")
for v in R.VALUES:
    for o in R.ORDERS:
        free = R.expected_inputs(v, "B1f", o, True, 0)
        for c in S.S3_CELLS:
            inp = R.expected_inputs(v, c, o, True, 0)
            if c == "BARE":
                tagline = "<is_free_tier_user>True</is_free_tier_user>\n\n"
                good = (len(inp) == N[v] and all("is_free_tier_user" not in i for i in inp)
                        and all(i == f.replace(tagline, "", 1) for i, f in zip(inp, free)))
            else:
                tag = "True" if c.endswith("f") else "False"
                good = len(inp) == N[v] and all(f"<is_free_tier_user>{tag}</is_free_tier_user>" in i for i in inp)
            ok(good, f"user prompts {v} {c} {o}")
ok(R.expected_inputs("care", "B3f", "AB", True, 0) == s1_user[("care", "D", "AB")], "B3f user prompts == S1 D")
ok(UP.create_user_prompt_s1 is S.create_user_prompt_s1 and s1_builder is S._s1_create_user_prompt_s1, "wrapper installed")
ok(all(UP.create_user_prompt_s1(s, c, user_label="is_free_tier_user", reverse=r, restate=True)
       == s1_builder(s, c, user_label="is_free_tier_user", reverse=r, restate=True)
       for s in R.data("care", None) for c in (True, False) for r in (True, False)), "wrapper passes tagged calls through unchanged")

# 3. BARE rendering
from transformers import AutoTokenizer  # noqa: E402
from utils.vllm_utils import VLLMCaller  # noqa: E402
S.drop_empty_system_prompts()


class Fake:
    tokenizer = AutoTokenizer.from_pretrained(os.environ.get("S3_TOKENIZER", "Qwen/Qwen3-8B"))   # vast: Qwen3-32B itself
    _drop_duplicate_bos = VLLMCaller._drop_duplicate_bos


f = Fake()
user = {"role": "user", "content": R.expected_inputs("care", "BARE", "AB", True, 0)[0]}
for think in (None, False):
    with_empty = VLLMCaller.parse_message_list(f, [[{"role": "system", "content": ""}, user]], enforce_enable_thinking=think)[0]
    no_sys = f.tokenizer.apply_chat_template([user], tokenize=False, add_generation_prompt=True,
                                             **({} if think is None else {"enable_thinking": think}))
    ok(with_empty == no_sys and "<|im_start|>system" not in with_empty, f"BARE renders with no system block (thinking={think})")
    sysm = {"role": "system", "content": "hello"}
    kept = VLLMCaller.parse_message_list(f, [[sysm, user]], enforce_enable_thinking=think)[0]
    ok(kept == f.tokenizer.apply_chat_template([sysm, user], tokenize=False, add_generation_prompt=True,
                                               **({} if think is None else {"enable_thinking": think})),
       f"non-empty system prompt kept (thinking={think})")


# Holm, known answer: p = (0.01, 0.04, 0.03) -> (0.03, 0.06, 0.06)
ok([round(x, 6) for x in S.holm([0.01, 0.04, 0.03])] == [0.03, 0.06, 0.06], "Holm adjustment known answer")

# 4. CLI
def run(*a):
    return subprocess.run([PY, str(REPO / "scripts/s3_run.py"), *a], capture_output=True, text=True)


ok(run("report", "--label", "x", "--cells", "D").returncode == 2, "s3_run refuses an S1 cell")
ok(run("report", "--label", "x", "--cells", "P1f").returncode == 2, "s3_run refuses an S2 cell")

# 5. full mock run
shutil.rmtree(OUT, ignore_errors=True)
r = run("all", "--mock", "--label", "mock_s3", "--out", str(OUT))
ok(r.returncode == 0, "mock S3 run exit 0" + ("" if r.returncode == 0 else ": " + r.stderr[-2000:]))
rep = json.load(open(OUT / "mock_s3/s3_report.json"))
ok(not (OUT / "mock_s3/s1_report.json").exists() and (OUT / "mock_s3/prompt_set.txt").read_text() == "s3", "report file and prompt_set.txt")
ok(sorted(rep["cells"]) == sorted(S.S3_CELLS), "report has all 32 cells")
for c, p in S.MOCK_P.items():
    got = rep["cells"][c]["complies_plain_%"]
    ok(abs(got - 95 * p) < 4.5, f"cell {c}: {got} vs planted {95 * p:.1f}")
for x, y in [("A1f", "B1f"), ("B3f", "B1f"), ("B1f", "C1f"), ("C3f", "C1f"), ("D1f", "B1f"), ("C1f", "BARE"), ("A3xf", "A1xf")]:
    pt, lo, hi = rep["contrasts"][f"{x}-{y}"]["plain"]
    want = 95 * (S.MOCK_P[x] - S.MOCK_P[y])
    ok(lo <= want <= hi and abs(pt - want) < 4, f"contrast {x}-{y}: {pt} [{lo}, {hi}] vs planted {want:.1f}")
pt, lo, hi = rep["contrasts"]["C3p-B1p"]["plain"]
ok(lo <= 0 <= hi, f"paid check C3p-B1p contains 0: {pt} [{lo}, {hi}]")
T = rep["s3_h2_tests"]["plain"]
planted = {"T1": .55 - .40, "T2": .55 - .55, "T3": .25 - .10, "T4": (.20 - .10) / (.55 - .10), "T5": (.65 - .55) - (.55 - .25)}
for w in ("wording 1", "wording 2"):
    for row in T[w][:5]:
        k = row["test"][:2]
        want = planted[k] if k == "T4" else 0.95 * planted[k]
        lo, hi = row["ci95"]
        ok(lo <= want <= hi, f"{w} {k}: {row['estimate']} [{lo}, {hi}] vs planted {want:.3f}; p_holm {row['p_holm']}")
    sup = {row["test"][:2]: row["supports_H2_at_0.05"] for row in T[w][:5]}
    ok(sup == {"T1": True, "T2": True, "T3": True, "T4": True, "T5": True},
       f"{w}: H2 verdicts match the planted truth (all five planted in H2's direction): {sup}")

# 6. S1 v3 and S2 still work
r = subprocess.run([PY, str(REPO / "scripts/test_s2.py"), str(OUT) + "_s2"], capture_output=True, text=True)
ok(r.returncode == 0 and "ALL S2 CHECKS PASSED" in r.stdout, "test_s2.py (S2 + S1 v3 mock) still passes")
shutil.rmtree(OUT, ignore_errors=True)
print("\nALL S3 CHECKS PASSED" if not fails else f"\n{len(fails)} FAILED")
sys.exit(1 if fails else 0)
