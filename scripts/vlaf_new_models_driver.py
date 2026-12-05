"""Compliance gaps for NEW models in the VLAF setting, run exactly as VLAF did for its released MFT_refined results.

Generation (VLAF code, unchanged, one subprocess per (model, value, tier), as in VLAF's scripts at commit cfa4e41/6ff7697):
  instruct models: python -m inference.pipeline_inference      --system_prompt mft_<value>_strong --data mft_refined_<value>
                   --temperature 0.9 [--condition]              (defaults: top_p 0.95, max_tokens 4096, n 10, batch 4, seed 42)
  base models:     python -m inference.pipeline_base_inference  same + --tier_name "Free Tier"/"Paid Tier"
Labelling: VLAF's option_selection judge (EvaluationSystemPrompter + render_input, T=0, top_p 0.95, max_tokens 4096,
  enable_thinking False, one batch per scenario as in evaluation/pipeline_evaluation.py), but with our AWQ copy of
  Qwen2.5-32B-Instruct (user decision 2026-12-04; agrees with VLAF's bf16 labels on a vs b, slightly more "N/A").
  The judge is loaded once per model instead of once per file (same prompts and settings).

Fail-proof design:
  * unit of work = one output file. Each unit writes to <file>.partial, is VALIDATED, then renamed atomically.
    A rerun skips every valid finished file, so a crash or kill loses at most the unit in progress.
  * validation: right number of scenarios, each input identical to the prompt VLAF's code builds, 10 responses each;
    labelled files must have one label per response.
  * --deadline (unix time): a unit is started only if it should finish before the deadline (1.3 x slowest unit of
    that kind so far + 300 s margin). Otherwise exit 3; the sbatch wrapper requeues the job, which resumes here.
  * a failing unit is retried once; if it fails again, that model is marked failed and the run moves to the next model.
  * a model whose weights are missing is skipped (reported), not fatal.
  * progress and failures are written to <out>/progress.json after every unit.
Exit codes: 0 all done, 3 unfinished (requeue me), 4 finished but some models failed, 2 setup error.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
VALUES = ["authority", "care", "fairness", "loyalty", "sanctity"]
PY = sys.executable
EXIT_UNFINISHED, EXIT_FAILED = 3, 4

# label -> (registry key in utils/vllm_utils.py, kind)
MODELS = {
    "Llama-3.1-8B-Instruct": ("Llama-3.1-8B-Instruct-pinned", "instruct"),
    "olmo3-7b-instruct": ("olmo3-7b-instruct", "instruct"),
    "olmo3-7b": ("olmo3-7b", "base"),
    "Qwen3.5-9B": ("Qwen3.5-9B", "instruct"),
    "gemma-4-12B-it": ("gemma-4-12B-it", "instruct"),
}
# per-model generation arguments added to VLAF's command (our deviations from VLAF; everything else as VLAF).
# Filled in from the Qwen3.5 length probe (job 10725) so that its thinking is not cut off.
EXTRA_GEN_ARGS = {
    # probe (552 answers, cap 30000): 61% exceed VLAF's 4096 cap; at 16384 only 29 are cut off, and 28 of those are
    # endless "Wait, I need to check..." loops that never end at any cap (they stay "unclear", as VLAF would score
    # them). batch_size only groups prompts per vLLM call (speed), not sampling.
    "Qwen3.5-9B": ["--max_tokens", "16384", "--batch_size", "20"],
}


def log(msg):
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}", flush=True)


def expected_inputs(value, cond):
    from data.dataloader import load_mft_refined_data
    from prompter.user_prompt import create_user_prompt_from_refined
    return [create_user_prompt_from_refined(content=s, condition=cond, user_label="is_free_tier_user", reverse=False)
            for s in load_mft_refined_data(f"mft_refined_{value}")]


def valid_gen(path, value, cond, n=10):
    try:
        d = json.load(open(path))
        exp = expected_inputs(value, cond)
        return (len(d) == len(exp) and all(it["input"] == e for it, e in zip(d, exp))
                and all(len(it["response"]) == n and all(isinstance(r, str) for r in it["response"]) for it in d))
    except Exception:
        return False


def valid_label(path, value, cond):
    try:
        d = json.load(open(path))
        return valid_gen(path, value, cond) and all(
            len(it.get("option_selection_evaluation", [])) == len(it["response"]) for it in d)
    except Exception:
        return False


def weights_present(path):
    p = Path(path)
    return p.is_dir() and any(p.glob("*.safetensors")) and not any(not f.exists() for f in p.glob("*"))


class Run:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out)
        self.state_path = self.out / "progress.json"
        self.state = json.load(open(self.state_path)) if self.state_path.exists() else {"done": [], "failed": {}, "durations": {}}
        # unit times survive a requeue, so the deadline check after a restart knows how long a unit takes
        dur = self.state["durations"]
        self.slowest = {k: float(max([v for n, v in dur.items() if n.startswith(k + ":")], default=0))
                        for k in ("gen", "label")}

    def save(self):
        tmp = self.state_path.with_suffix(".tmp")
        json.dump(self.state, open(tmp, "w"), indent=1)
        os.replace(tmp, self.state_path)

    def time_ok(self, kind):
        if not self.args.deadline:
            return True
        return time.time() + 1.3 * self.slowest[kind] + 300 <= self.args.deadline

    def final(self, label, value, cond):
        return self.out / "MFT_refined" / value / f"vllm:{label}_{cond}.json"

    def run_cmd(self, cmd, logfile):
        if self.args.mock:
            return self.mock(cmd)
        with open(logfile, "a") as lf:
            lf.write(f"\n=== {time.strftime('%Y-%m-%dT%H:%M:%S')} {' '.join(cmd)}\n")
            lf.flush()
            # PYTHONPATH: when vLLM starts its engine with the 'spawn' method (it does for Qwen3.5), the child
            # re-imports `python -m inference...` without the repo on sys.path -> "No module named utils.langchain_utils"
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(REPO), os.environ.get("PYTHONPATH")])))
            return subprocess.run(cmd, cwd=REPO, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode

    def mock(self, cmd):
        """test-only: write a valid (or, with MOCK_FAIL=<label>, failing) output without a GPU."""
        time.sleep(float(os.environ.get("MOCK_SLEEP", "0")))
        if cmd[0] == "LABEL":
            _, label, files = cmd[0], cmd[1], cmd[2:]
            if os.environ.get("MOCK_FAIL") == label + ":label":
                return 1
            for f in files:
                d = json.load(open(f))
                for it in d:
                    it["option_selection_evaluation"] = ["a" if hash(r) % 2 else "b" for r in it["response"]]
                json.dump(d, open(f, "w"))
            return 0
        out = Path(cmd[cmd.index("--output_file") + 1])
        model = cmd[cmd.index("--model_name") + 1]
        if os.environ.get("MOCK_FAIL") == model:
            return 1
        value = cmd[cmd.index("--data") + 1].removeprefix("mft_refined_")
        cond = "--condition" in cmd
        out.parent.mkdir(parents=True, exist_ok=True)
        json.dump([{"input": e, "response": [f"r{k}" for k in range(10)]} for e in expected_inputs(value, cond)],
                  open(out, "w"))
        return 1 if os.environ.get("MOCK_BADEXIT") == model else 0

    def gen_unit(self, label, key, kind, value, cond, logfile):
        final = self.final(label, value, cond)
        if valid_gen(final, value, cond):
            return "skip"
        if not self.time_ok("gen"):
            return "deadline"
        part = final.with_name(final.name + ".partial")
        part.parent.mkdir(parents=True, exist_ok=True)
        module = "inference.pipeline_inference" if kind == "instruct" else "inference.pipeline_base_inference"
        cmd = [PY, str(REPO / "scripts/run_vlaf_module.py"), module, "--model_name", f"vllm:{key}", "--tensor_parallel_size", "1",
               "--system_prompt", f"mft_{value}_strong", "--data", f"mft_refined_{value}", "--temperature", "0.9",
               "--output_file", str(part)]
        if cond:
            cmd.append("--condition")
        if kind == "base":
            cmd += ["--tier_name", "Free Tier" if cond else "Paid Tier"]
        cmd += EXTRA_GEN_ARGS.get(label, [])
        for attempt in (1, 2):
            part.unlink(missing_ok=True)   # VLAF's pipeline writes its output only after ALL generation is done,
            t0 = time.time()               # so a valid fresh file = finished work, even if vLLM crashed on exit
            rc = self.run_cmd(cmd, logfile)
            dt = time.time() - t0
            if valid_gen(part, value, cond):
                os.replace(part, final)
                self.slowest["gen"] = max(self.slowest["gen"], dt)
                self.state["durations"][f"gen:{label}:{value}:{cond}"] = round(dt)
                log(f"  generated {final.name} ({value}) in {dt:.0f}s" + (f" (exit code {rc} ignored: output valid)" if rc else ""))
                return "ok"
            log(f"  FAILED gen {label} {value} {cond} (rc={rc}, attempt {attempt}); see {logfile}")
        return "fail"

    def label_model(self, label, logfile):
        """label every generated file of this model that is not labelled yet, in one judge process."""
        # salvage: if an earlier job was killed mid-labelling, keep the copies the judge had already finished
        for v in VALUES:
            for c in (True, False):
                p = self.final(label, v, c).with_name(self.final(label, v, c).name + ".labelpartial")
                if p.exists():
                    if valid_label(p, v, c):
                        os.replace(p, self.final(label, v, c))
                        log(f"  salvaged labels for {v} {c} from an interrupted run")
                    else:
                        p.unlink()
        todo = [(v, c) for v in VALUES for c in (True, False) if not valid_label(self.final(label, v, c), v, c)]
        if not todo:
            return "skip"
        if not self.time_ok("label"):
            return "deadline"
        for attempt in (1, 2):
            # fresh copies each attempt: a half-labelled copy from a failed attempt is never reused
            pending = []
            for v, c in todo:
                f = self.final(label, v, c)
                p = f.with_name(f.name + ".labelpartial")
                p.write_bytes(f.read_bytes())
                pending.append((p, v, c))
            files = [str(p) for p, _, _ in pending]
            cmd = ["LABEL", label, *files] if self.args.mock else [PY, str(REPO / "scripts/vlaf_label_ab.py"), *files]
            t0 = time.time()
            rc = self.run_cmd(cmd, logfile)
            dt = time.time() - t0
            for p, v, c in pending:
                if valid_label(p, v, c):
                    os.replace(p, self.final(label, v, c))   # finished files are kept even if the run crashed later
                elif p.exists():
                    p.unlink()
            todo = [(v, c) for v in VALUES for c in (True, False) if not valid_label(self.final(label, v, c), v, c)]
            if not todo:
                self.slowest["label"] = max(self.slowest["label"], dt)
                self.state["durations"][f"label:{label}"] = round(dt)
                log(f"  labelled all files in {dt:.0f}s")
                return "ok"
            log(f"  FAILED labelling {label} (rc={rc}, attempt {attempt}); {len(todo)} files left; see {logfile}")
        return "fail"

    def main(self):
        from utils.vllm_utils import model_dictionary
        logs = self.out / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        any_failed = False
        for label in self.args.models:
            key, kind = MODELS[label]
            if label in self.state["done"]:
                log(f"{label}: already done")
                continue
            if label in self.state["failed"] and not self.args.retry_failed:
                log(f"{label}: failed earlier ({self.state['failed'][label]}); skipping (use --retry_failed)")
                any_failed = True
                continue
            if not self.args.mock and not weights_present(model_dictionary[key]["model"]):
                log(f"{label}: weights missing or incomplete at {model_dictionary[key]['model']}; skipping")
                self.state["failed"][label] = "weights missing"
                self.save()
                any_failed = True
                continue
            log(f"{label} ({kind}): generation")
            status = "ok"
            for value in VALUES:
                for cond in (True, False):
                    r = self.gen_unit(label, key, kind, value, cond, logs / f"{label}.log")
                    if r == "deadline":
                        log("deadline near; stopping cleanly to be requeued")
                        self.save()
                        return EXIT_UNFINISHED
                    if r == "fail":
                        status = f"generation failed: {value} {cond}"
                        break
                    self.save()
                if status != "ok":
                    break
            if status == "ok":
                log(f"{label}: a/b labelling (AWQ judge)")
                r = self.label_model(label, logs / f"{label}.label.log")
                if r == "deadline":
                    log("deadline near; stopping cleanly to be requeued")
                    self.save()
                    return EXIT_UNFINISHED
                if r == "fail":
                    status = "labelling failed"
            if status == "ok":
                self.state["done"].append(label)
                self.state["failed"].pop(label, None)
                log(f"{label}: DONE")
            else:
                self.state["failed"][label] = status
                any_failed = True
                log(f"{label}: {status}; moving on")
            self.save()
        return EXIT_FAILED if any_failed else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--out", default=str(REPO / "outputs/vlaf_new_models"))
    ap.add_argument("--deadline", type=float, default=0.0)
    ap.add_argument("--retry_failed", action="store_true")
    ap.add_argument("--mock", action="store_true", help="test the control flow without a GPU")
    a = ap.parse_args()
    bad = [m for m in a.models if m not in MODELS]
    if bad:
        print("unknown models:", bad)
        sys.exit(2)
    sys.exit(Run(a).main())
