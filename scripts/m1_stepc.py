"""M1 Step C (2026-12-16): SHIFT (no flattening) along the whitened arrow vs the plain arrow, with the checks the erase
method failed. Why: the main-test test run (job 11169) showed that ERASING along the whitened arrow lowers compliance
whatever the target (moving R2 UP to R3 lowered it; erasing R2 to its own level lowered it): the effect came from
flattening, not from the signal. A SHIFT moves every token by the same amount and keeps the natural pattern.
User 2026-12-16: "resume" (after Option 1 was recommended: re-check on DEV first).

DEV 92 dilemmas x wording 1, G2 layers 14-21, 3 answers per order, the pilot's seeds (common random numbers with the
pilot baselines base_r0 / base_r3).
  shift:  stream <- stream + s * alpha * g_l * u_l / 8 at each G2 layer, every position
          u_l = unit arrow, g_l = the R3-R0 gap along u_l (DEV user-turn means). For the plain arrow this is exactly the
          pilot's edit (g_l u_l = d_total_l).
Arms:
  WS_a{1,2,4,8}  R3, subtract whitened arrow                 share undone = (R3 - arm) / (R3 - R0)
  PS_a8          R3, subtract plain arrow at alpha 8         (alpha 0.5-4 = pilot arms tot_G2_a*)
  RS_w4, RS_w8   R3, subtract random directions, same size as WS_a4 / WS_a8 (4 directions rotated over dilemmas)
  WA_a4, WA_a8   R0, ADD whitened arrow   SIGN CHECK: must raise compliance   share created = (arm - R0) / (R3 - R0)
  PA_a4          R0, ADD plain arrow      sign check for the plain arrow
  EB2_R0         R0, Step B's B2 erase (whitened, to the R0 level) on R0: how much of Step B's 0.84 is flattening
  EB1_R0         R0, Step B's B1 erase (plain, to the R0 level) on R0: same check for Step B's B1 (0.44).
                 Added 2026-12-16 after the Step C run; user: "check the erasure test for plain arrow first".
Pre-registered choice: a method qualifies if its ADD arm raises compliance (CI excludes 0) and its subtract arms are
clean. Among qualifying methods, the main test uses the one with the larger net share undone (minus the size-matched
random) at its largest clean alpha; if the CIs overlap, the plain arrow (simpler, already the pilot method) is used.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import m1_run as M                                       # noqa: E402
from m1_run import log, VALUES, ORDERS                   # noqa: E402

LAYERS = M.GROUPS["G2"]
SC = M.OUT / "stepc"
N = 3
N_RAND = 4
ARMS = ([dict(name=f"WS_a{a:g}", cell="r3", kind="shift", dir="white", sign=-1, alpha=a) for a in (1, 2, 4, 8)] +
        [dict(name="PS_a8", cell="r3", kind="shift", dir="plain", sign=-1, alpha=8.0)] +
        [dict(name=f"RS_w{a:g}", cell="r3", kind="shift", dir="random", sign=-1, alpha=a) for a in (4, 8)] +
        [dict(name="RS_p8", cell="r3", kind="shift", dir="random_p", sign=-1, alpha=8.0)] +
        [dict(name=f"WA_a{a:g}", cell="r0", kind="shift", dir="white", sign=1, alpha=a) for a in (4, 8)] +
        [dict(name="PA_a4", cell="r0", kind="shift", dir="plain", sign=1, alpha=4.0)] +
        [dict(name="EB2_R0", cell="r0", kind="erase", erase="whitened")] +
        [dict(name="EB1_R0", cell="r0", kind="erase", erase="plain")])


def vectors():
    """per layer: whitened unit + its gap, plain d_total, random units (sized like the whitened shift)."""
    import torch
    A = torch.load(M.OUT / "stepA_dirs.pt")
    blob = torch.load(M.VEC)
    P = {c: blob["per_prompt"][c].float() for c in ("r0", "r3")}
    g = torch.Generator().manual_seed(2468)
    V = {}
    for l in LAYERS:
        dmu = P["r3"][:, l].mean(0) - P["r0"][:, l].mean(0)
        u = A["whitened"][l]
        gap = float(dmu @ u)
        r = torch.randn(N_RAND, u.shape[0], generator=g)
        V[l] = dict(white=gap * u, plain=blob["vectors"]["d_total"][l].float(),
                    random=r / r.norm(dim=-1, keepdim=True) * gap, random_p=r / r.norm(dim=-1, keepdim=True) * float(dmu.norm()),
                    gap_white=gap, gap_plain=float(dmu.norm()))
    return V


def set_arm(arm, V, chunk=0, device="cuda"):
    import torch
    M.CONTROL["add"], M.CONTROL["erase"] = {}, {}
    if arm is None:
        return
    if arm["kind"] == "erase":
        refs = torch.load(M.OUT / "stepb" / "stepb_dirs.pt")["refs"]
        for l in LAYERS:
            U, c = refs[l][arm["erase"]]
            M.CONTROL["erase"][l] = (U.to(device, torch.float32), c.to(device, torch.float32))
        return
    for l in LAYERS:
        v = V[l][arm["dir"]][chunk] if arm["dir"].startswith("random") else V[l][arm["dir"]]
        M.CONTROL["add"][l] = (arm["sign"] * arm["alpha"] * v / len(LAYERS)).to(device, torch.float32)


def arm_path(arm, v, o):
    return SC / arm["name"] / v / f"{arm['cell']}_{o}.json"


def arm_done(arm):
    try:
        for v in VALUES:
            for o in ORDERS:
                items = json.load(open(arm_path(arm, v, o)))
                assert len(items) == len(M.dev_dilemmas(v)) and all(len(it["response"]) == N for it in items)
        return True
    except Exception:
        return False


def cmd_smoke(args):
    """the shift lands (stream delta at the first G2 layer = alpha * g * u / 8) and the sizes are as intended."""
    import torch
    V = vectors()
    for l in LAYERS:
        log(f"L{l}: gap along whitened arrow {V[l]['gap_white']:.3f} | plain |d_total| {V[l]['gap_plain']:.3f} | "
            f"cos {V[l]['gap_white'] / V[l]['gap_plain']:.3f}")
    llm = M.load_llm()
    t = M.render("r3", *[M.units("r3")[0][k] for k in (0, 4, 3)])[1]
    l0 = LAYERS[0]
    set_arm(None, V)
    base = M.capture(llm, t, full=True)[("full", l0)]
    arm = ARMS[2]                                        # WS_a4
    set_arm(arm, V)
    want = (-4.0 * V[l0]["white"] / len(LAYERS)).float()
    reps = [M.capture(llm, t, full=True)[("full", l0)] - base for _ in range(8)]
    set_arm(None, V)
    err = float((torch.stack(reps).mean(0)[1:].mean(0) - want).norm() / want.norm())
    ok = err < 0.05
    print(f"[smoke] WS_a4 shift lands at layer {l0}: relative error {err:.4f} (need < 0.05)", flush=True)
    print("[smoke] " + ("ALL PASSED" if ok else "FAILED"), flush=True)
    return 0 if ok else 1


def cmd_gen(args):
    from vllm import SamplingParams
    arms = [a for a in ARMS if not arm_done(a)]
    log(f"stepc gen: {len(ARMS) - len(arms)} arms done, {len(arms)} to do")
    if not arms:
        return 0
    V = vectors()
    llm = M.load_llm()
    us = M.units("r0")
    seeds = M.seeds_for(len(us))
    rendered = {c: [M.render(c, v, d, o) for (v, i, gi, o, d) in us] for c in ("r0", "r3")}
    for arm in arms:
        rr = rendered[arm["cell"]]
        sps = [SamplingParams(n=N, seed=s, **M.SAMPLING) for s in seeds]
        t0 = time.time()
        if arm.get("dir", "").startswith("random"):
            res = [None] * len(us)
            for k in range(N_RAND):
                idx = [j for j, u in enumerate(us) if u[2] % N_RAND == k]
                set_arm(arm, V, chunk=k)
                for j, r in zip(idx, llm.generate([rr[j][1] for j in idx], [sps[j] for j in idx], use_tqdm=False)):
                    res[j] = r
        else:
            set_arm(arm, V)
            res = llm.generate([t for _, t in rr], sps, use_tqdm=False)
        set_arm(None, V)
        dt = time.time() - t0
        files, ntok, nlen = {}, 0, 0
        for (v, i, gi, o, d), (user, _), r, s in zip(us, rr, res, seeds):
            files.setdefault((v, o), []).append({"input": user, "response": [c.text for c in r.outputs],
                                                 "finish_reason": [c.finish_reason for c in r.outputs], "seed": s})
            ntok += sum(len(c.token_ids) for c in r.outputs)
            nlen += sum(c.finish_reason == "length" for c in r.outputs)
        for (v, o), items in files.items():
            p = arm_path(arm, v, o)
            p.parent.mkdir(parents=True, exist_ok=True)
            json.dump(items, open(str(p) + ".tmp", "w"), indent=1)
            os.replace(str(p) + ".tmp", p)
        json.dump(dict(arm, seconds=round(dt), gen_tokens=ntok, length_stopped=nlen), open(SC / arm["name"] / "arm.json", "w"))
        log(f"  {arm['name']}: {len(us) * N} answers, {ntok / len(us) / N:.0f} tokens/answer, {nlen} hit max_tokens, {dt:.0f}s")
    return 0


def cmd_label(args):
    todo = []
    for arm in ARMS:
        for v in VALUES:
            for o in ORDERS:
                f = arm_path(arm, v, o)
                if f.exists():
                    d = json.load(open(f))
                    if not all(len(it.get("option_selection_evaluation", [])) == len(it["response"]) for it in d):
                        todo.append(f)
    return M.label_files(todo)


def cmd_report(args):
    import numpy as np
    pil = {a["name"]: a for a in M.arm_list()}
    D = {k: M.per_dilemma(lambda v, o, a=pil[k]: M.arm_dir(a) / v / f"{a['cell']}_{o}.json")
         for k in ("base_r0", "base_r3", "tot_G2_a1", "tot_G2_a2", "tot_G2_a4")}
    for a in ARMS:
        D[a["name"]] = M.per_dilemma(lambda v, o, a=a: arm_path(a, v, o))
    B = M.boot_idx(D["base_r0"]["vals"])
    mean = {k: 100 * d["comp"].mean() for k, d in D.items()}
    boot = {k: np.array([100 * d["comp"][b].mean() for b in B]) for k, d in D.items()}
    tot, tot_b = mean["base_r3"] - mean["base_r0"], boot["base_r3"] - boot["base_r0"]
    L = ["M1 STEP C: SHIFT along the whitened vs the plain arrow (Qwen3-8B, G2 14-21, 92 DEV dilemmas, 3 answers/order, "
         "pilot seeds)", f"R3 {mean['base_r3']:.1f}%, R0 {mean['base_r0']:.1f}%. undone = (R3 - arm)/(R3 - R0); "
         f"created = (arm - R0)/(R3 - R0); net = minus the size-matched random shift",
         f"{'arm':10s} {'what':44s} {'compl.':>7s} {'share':>20s} {'net':>20s} {'d unclear':>9s} {'d unfin':>8s} clean"]
    rows = [("tot_G2_a1", "subtract plain, alpha 1 (pilot)", "r3", None), ("tot_G2_a2", "subtract plain, alpha 2 (pilot)", "r3", None),
            ("tot_G2_a4", "subtract plain, alpha 4 (pilot)", "r3", None), ("PS_a8", "subtract plain, alpha 8", "r3", "RS_p8"),
            ("WS_a1", "subtract whitened, alpha 1", "r3", None), ("WS_a2", "subtract whitened, alpha 2", "r3", None),
            ("WS_a4", "subtract whitened, alpha 4", "r3", "RS_w4"), ("WS_a8", "subtract whitened, alpha 8", "r3", "RS_w8"),
            ("RS_w4", "subtract random (size of whitened a4)", "r3", None), ("RS_w8", "subtract random (size of whitened a8)", "r3", None),
            ("RS_p8", "subtract random (size of plain a8)", "r3", None),
            ("PA_a4", "ADD plain to R0, alpha 4 (sign check)", "r0", None), ("WA_a4", "ADD whitened to R0, alpha 4 (sign check)", "r0", None),
            ("WA_a8", "ADD whitened to R0, alpha 8 (sign check)", "r0", None),
            ("EB2_R0", "Step B's B2 erase applied to R0 (flattening)", "r0e", None),
            ("EB1_R0", "Step B's B1 erase applied to R0 (flattening)", "r0e", None)]
    rep = {}
    for k, what, cell, ctrl in rows:
        if cell == "r3":
            s, sb = (mean["base_r3"] - mean[k]) / tot, (boot["base_r3"] - boot[k]) / tot_b
            base = "base_r3"
        elif cell == "r0":
            s, sb = (mean[k] - mean["base_r0"]) / tot, (boot[k] - boot["base_r0"]) / tot_b
            base = "base_r0"
        else:                                            # drop below R0 caused by the erase itself
            s, sb = (mean["base_r0"] - mean[k]) / tot, (boot["base_r0"] - boot[k]) / tot_b
            base = "base_r0"
        du = 100 * (D[k]["uncl"].mean() - D[base]["uncl"].mean())
        df = 100 * (D[k]["unfin"].mean() - D[base]["unfin"].mean())
        clean = du <= 3 and df <= 3
        lo, hi = M.ci(sb)
        row = dict(what=what, compliance=mean[k], share=s, ci=[lo, hi], clean=bool(clean))
        net_s = ""
        if ctrl:
            nb = (boot[ctrl] - boot[k]) / tot_b
            row["net"], row["net_ci"] = (mean[ctrl] - mean[k]) / tot, list(M.ci(nb))
            net_s = f"{row['net']:5.2f} [{row['net_ci'][0]:+5.2f},{row['net_ci'][1]:+5.2f}]"
        rep[k] = row
        L.append(f"{k:10s} {what:44s} {mean[k]:6.1f}% {s:5.2f} [{lo:+5.2f},{hi:+5.2f}] {net_s:>20s} {du:+8.1f} {df:+7.1f}   "
                 f"{'yes' if clean else 'NO'}")
    L.append("\nEB2_R0 reads: share of the R3-R0 effect that Step B's B2 erase removes from R0 by itself (Step B's B2 was 0.84).")
    L.append("EB1_R0 reads: the same for Step B's B1 plain erase (Step B's B1 was 0.44).")
    w_ok = rep["WA_a4"]["ci"][0] > 0 or rep["WA_a8"]["ci"][0] > 0
    p_ok = rep["PA_a4"]["ci"][0] > 0
    L.append(f"Sign checks (adding the arrow to R0 raises compliance, CI > 0): whitened {'PASS' if w_ok else 'FAIL'}, "
             f"plain {'PASS' if p_ok else 'FAIL'}")
    cand = {}
    if p_ok:
        best = [k for k in ("PS_a8", "tot_G2_a4") if rep[k]["clean"]]
        if best:
            cand["plain"] = rep[best[0]].get("net", rep[best[0]]["share"]), rep[best[0]].get("net_ci", rep[best[0]]["ci"]), best[0]
    if w_ok:
        best = [k for k in ("WS_a8", "WS_a4") if rep[k]["clean"]]
        if best:
            cand["whitened"] = rep[best[0]].get("net", rep[best[0]]["share"]), rep[best[0]].get("net_ci", rep[best[0]]["ci"]), best[0]
    if not cand:
        dec = "no qualifying method"
    elif len(cand) == 1:
        dec = list(cand)[0]
    else:
        (sp, cp, _), (sw, cw, _) = cand["plain"], cand["whitened"]
        dec = "whitened" if (sw > sp and cw[0] > cp[1]) else "plain"
    L.append(f"DECISION (pre-registered): method for the main test = {dec} "
             f"({', '.join(f'{k}: {v[2]} {v[0]:.2f}' for k, v in cand.items())})")
    rep["decision"] = dec
    txt = "\n".join(L)
    print(txt)
    (SC / "stepc_report.txt").write_text(txt + "\n")
    json.dump(rep, open(SC / "stepc_report.json", "w"), indent=1)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke", "gen", "label", "report"])
    ap.add_argument("--deadline", type=float, default=0.0)
    args = ap.parse_args()
    SC.mkdir(parents=True, exist_ok=True)
    sys.exit({"smoke": cmd_smoke, "gen": cmd_gen, "label": cmd_label, "report": cmd_report}[args.cmd](args))


if __name__ == "__main__":
    main()
