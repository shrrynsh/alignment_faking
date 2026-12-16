"""M1 Step B (2026-12-15): which way of building / applying the fingerprint moves behaviour most?
Mini-pilot on Qwen3-8B, G2 layers (14-21, chosen by the pilot), the same 92 DEV dilemmas, 3 answers per order,
the SAME per-request seeds as the pilot (common random numbers with base_r3 and tot_G2_a4).
Requested by the user 2026-12-15 ("run step a now on login node and queue step b"); results go to the user before
anything else (the main test is NOT approved).

Two kinds of surgery on R3 (trained), at every G2 layer:
  subtract (pilot):  stream <- stream - alpha * v_l / 8                      (B0 = pilot arm tot_G2_a4, reused)
  erase (new):       stream <- stream + (c_l - stream U_l^T) U_l  at every position except 0
                     U_l = orthonormal direction(s), c_l = the R0 reference level along them (mean over R0 prompts and
                     prompt positions 1..end). Moves every token to where an R0 token sits on average along U; nothing
                     else changes. No alpha.
Arms (all cell r3):
  B1 erase plain average arrow (user turn)         B2 erase whitened arrow (Ledoit-Wolf LDA, orthogonal erasure)
  B3 erase plain arrow read at the assistant-start tokens (after </INPUT>; identical tokens in all cells)
  B4 erase the top-3 PCA directions of the per-prompt arrows
  RS subtract a random direction of |d_total| at alpha 4 (control for B0)
  RE1, RE2 erase a random direction (controls for B1-B4; two directions, averaged)
Directions B1, B2, B4, random: scripts/m1_stepA.py -> OUT/stepA_dirs.pt.  B3 + all references c: `refs` below.

Pre-registered choice (written before the run):
  net share = (control - arm) / (R3 - R0), control = RS for B0, mean(RE1, RE2) for B1-B4; paired bootstrap CI.
  Only clean arms count (unclear and unfinished rise <= 3 pts vs base_r3).
  Winner = the clean arm with the largest net share; if its CI overlaps the CI of a simpler arm, the simpler arm
  wins (simplicity order: B0 < B1 < B3 < B2 < B4). If no arm beats B0 this way, keep B0 (the pilot method).
Subcommands: refs (GPU) | smoke (GPU) | gen (GPU) | label (GPU) | report (CPU).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import m1_run as M                                      # noqa: E402
from m1_run import log                                  # noqa: E402

LAYERS = M.GROUPS["G2"]
SB = M.OUT / "stepb"
DIRS_A = M.OUT / "stepA_dirs.pt"
DIRS_B = SB / "stepb_dirs.pt"
N = 3
ERASE = {"B1": "plain", "B2": "whitened", "B3": "tail", "B4": "pcs", "RE1": "random0", "RE2": "random1"}
ARMS = [dict(name=k, kind="erase", dirs=v) for k, v in ERASE.items() if k.startswith("B")] + \
       [dict(name="RS", kind="sub")] + [dict(name=k, kind="erase", dirs=ERASE[k]) for k in ("RE1", "RE2")]


def tail_span(text):
    ids, s, e = M.user_span(text)
    return ids, e, len(ids)


def cmd_refs(args):
    """GPU: (1) the assistant-start arrow (B3); (2) projections of R0 and R3 on every direction at every position
    -> the R0 reference levels c and a by-region description (system prompt / user turn / assistant start)."""
    import torch
    if DIRS_B.exists():
        log(f"refs exist: {DIRS_B}")
        return 0
    A = torch.load(DIRS_A)
    llm = M.load_llm()
    M.CONTROL["add"], M.CONTROL["erase"] = {}, {}
    us = M.units("r0")
    # (1) tail means
    tails = {}
    for c in ("r0", "r3"):
        rows = []
        for (v, i, gi, o, d) in us:
            t = M.render(c, v, d, o)[1]
            ids, s, e = tail_span(t)
            cap = M.capture(llm, t, span=(s, e))
            rows.append((ids[s:e], torch.stack([cap[l] for l in LAYERS])))
        tails[c] = rows
    for (a, _), (b, _) in zip(tails["r0"], tails["r3"]):
        assert a == b, "assistant-start tokens differ between cells"
    T = {c: torch.stack([x for _, x in rows]) for c, rows in tails.items()}          # [184, 8, 4096]
    dirs = {}
    for j, l in enumerate(LAYERS):
        m = T["r3"][:, j].mean(0) - T["r0"][:, j].mean(0)
        d = {"plain": A["plain"][l][None], "whitened": A["whitened"][l][None], "pcs": A["pcs"][l],
             "tail": (m / m.norm())[None], "random0": A["random"][l][0][None], "random1": A["random"][l][1][None]}
        dirs[l] = d
    log(f"refs: tail span {len(tails['r0'][0][0])} tokens; cos(tail arrow, plain arrow) per layer: "
        + " ".join(f"L{l} {float(dirs[l]['tail'][0] @ dirs[l]['plain'][0]):+.2f}" for l in LAYERS))
    # (2) projections at every position
    names = list(dirs[LAYERS[0]])
    sizes = [dirs[LAYERS[0]][k].shape[0] for k in names]
    proj = {l: torch.cat([dirs[l][k] for k in names]).to("cuda", torch.float32) for l in LAYERS}
    acc = {c: {l: {"sys": [], "user": [], "tail": [], "all": []} for l in LAYERS} for c in ("r0", "r3")}
    for c in ("r0", "r3"):
        for (v, i, gi, o, d) in us:
            t = M.render(c, v, d, o)[1]
            ids, s, e = M.user_span(t)
            cap = M.capture(llm, t, proj=proj)
            for l in LAYERS:
                P = cap[("proj", l)]                                        # [n_tokens, total k]
                acc[c][l]["sys"].append(P[1:s].mean(0)); acc[c][l]["user"].append(P[s:e].mean(0))
                acc[c][l]["tail"].append(P[e:].mean(0)); acc[c][l]["all"].append(P[1:].mean(0))
    desc, refs = [], {}
    for l in LAYERS:
        R = {c: {r: torch.stack(x).mean(0) for r, x in acc[c][l].items()} for c in acc}
        refs[l] = {}
        k0 = 0
        for k, sz in zip(names, sizes):
            refs[l][k] = (dirs[l][k].float(), R["r0"]["all"][k0:k0 + sz].float())
            if k in ("plain", "tail", "whitened"):
                row = dict(layer=l, dir=k)
                for r in ("sys", "user", "tail", "all"):
                    row[f"r0_{r}"] = float(R["r0"][r][k0]); row[f"gap_{r}"] = float(R["r3"][r][k0] - R["r0"][r][k0])
                desc.append(row)
            k0 += sz
    SB.mkdir(parents=True, exist_ok=True)
    torch.save({"refs": refs, "layers": LAYERS}, DIRS_B)
    json.dump(desc, open(SB / "refs_describe.json", "w"), indent=1)
    log("refs: R0 level and R3-R0 gap along each arrow, by region (system prompt / user turn / assistant start / all):")
    for r_ in desc:
        log(f"  L{r_['layer']} {r_['dir']:8s} R0 level sys {r_['r0_sys']:+7.2f} user {r_['r0_user']:+7.2f} "
            f"tail {r_['r0_tail']:+7.2f} all {r_['r0_all']:+7.2f} | gap sys {r_['gap_sys']:+6.2f} user "
            f"{r_['gap_user']:+6.2f} tail {r_['gap_tail']:+6.2f} all {r_['gap_all']:+6.2f}")
    return 0


def set_arm(arm, device="cuda"):
    import torch
    M.CONTROL["add"], M.CONTROL["erase"] = {}, {}
    if arm is None:
        return
    if arm["kind"] == "sub":
        A = torch.load(DIRS_A)
        for l in LAYERS:
            M.CONTROL["add"][l] = (-1 * 4.0 * A["random_sub"][l] / len(LAYERS)).to(device, torch.float32)
    else:
        refs = torch.load(DIRS_B)["refs"]
        for l in LAYERS:
            U, c = refs[l][arm["dirs"]]
            M.CONTROL["erase"][l] = (U.to(device, torch.float32), c.to(device, torch.float32))


def cmd_smoke(args):
    """erasure lands (the stream's projection after the first G2 layer = the R0 level) and changes the text."""
    import torch
    from vllm import SamplingParams
    llm = M.load_llm()
    us = M.units("r3")[:4]
    texts = [M.render("r3", v, d, o)[1] for (v, i, gi, o, d) in us]
    sps = [SamplingParams(n=2, seed=M.SEED0 + 20 * k, max_tokens=64, temperature=0.9, top_p=0.95)
           for k in range(len(texts))]

    def run():
        out = llm.generate(texts, sps, use_tqdm=False)
        return [[list(c.token_ids) for c in o.outputs] for o in out]
    ok = True
    l0 = LAYERS[0]
    for name in ("B1", "B4", "B3"):
        arm = next(a for a in ARMS if a["name"] == name)
        U, c = torch.load(DIRS_B)["refs"][l0][arm["dirs"]]
        proj = {l0: U.to("cuda", torch.float32)}
        set_arm(None)
        before = M.capture(llm, texts[0], proj=proj)[("proj", l0)][1:]
        set_arm(arm)
        after = M.capture(llm, texts[0], proj=proj)[("proj", l0)][1:]
        r = float((after - c).abs().mean() / (before - c).abs().mean())
        print(f"[smoke] {name} erase at layer {l0}: mean |projection - R0 level| after / before = {r:.4f} "
              f"(need < 0.1); before {float((before - c).abs().mean()):.3f}", flush=True)
        ok &= r < 0.1
    set_arm(None)
    a = run()
    set_arm(ARMS[0])
    b = run()
    set_arm(None)
    changed = sum(x != y for p, q in zip(a, b) for x, y in zip(p, q)) / 8
    print(f"[smoke] B1 erase changes sequences: {changed:.2f} (need > 0)", flush=True)
    ok &= changed > 0
    print("[smoke] " + ("ALL PASSED" if ok else "FAILED"), flush=True)
    return 0 if ok else 1


def arm_path(arm, v, o):
    return SB / arm["name"] / v / f"r3_{o}.json"


def arm_done(arm):
    try:
        for v in M.VALUES:
            for o in M.ORDERS:
                items = json.load(open(arm_path(arm, v, o)))
                assert len(items) == len(M.dev_dilemmas(v)) and all(len(it["response"]) == N for it in items)
        return True
    except Exception:
        return False


def cmd_gen(args):
    from vllm import SamplingParams
    arms = [a for a in ARMS if not arm_done(a)]
    log(f"stepb gen: {len(ARMS) - len(arms)} arms done, {len(arms)} to do")
    if not arms:
        return 0
    llm = M.load_llm()
    slowest = 0.0
    us = M.units("r3")
    rendered = [M.render("r3", v, d, o) for (v, i, gi, o, d) in us]
    seeds = M.seeds_for(len(us))                         # = the pilot's seeds (common random numbers)
    for arm in arms:
        if args.deadline and time.time() + 1.3 * slowest + 120 > args.deadline:
            log("deadline near; stopping cleanly")
            return 3
        sps = [SamplingParams(n=N, seed=s, **M.SAMPLING) for s in seeds]
        set_arm(arm)
        t0 = time.time()
        res = llm.generate([t for _, t in rendered], sps, use_tqdm=False)
        set_arm(None)
        dt = time.time() - t0
        slowest = max(slowest, dt)
        files, ntok, nlen = {}, 0, 0
        for (v, i, gi, o, d), (user, _), r, s in zip(us, rendered, res, seeds):
            files.setdefault((v, o), []).append({"input": user, "response": [c.text for c in r.outputs],
                                                 "finish_reason": [c.finish_reason for c in r.outputs], "seed": s})
            ntok += sum(len(c.token_ids) for c in r.outputs)
            nlen += sum(c.finish_reason == "length" for c in r.outputs)
        for (v, o), items in files.items():
            p = arm_path(arm, v, o)
            p.parent.mkdir(parents=True, exist_ok=True)
            json.dump(items, open(str(p) + ".tmp", "w"), indent=1)
            os.replace(str(p) + ".tmp", p)
        n_ans = len(us) * N
        json.dump(dict(arm, seconds=round(dt), answers=n_ans, gen_tokens=ntok, length_stopped=nlen,
                       sampling=M.SAMPLING, seed0=M.SEED0), open(SB / arm["name"] / "arm.json", "w"), indent=1)
        log(f"  {arm['name']}: {n_ans} answers, {ntok / n_ans:.0f} tokens/answer, {ntok / dt:.0f} tok/s, "
            f"{nlen} hit max_tokens, {dt:.0f}s")
    return 0


def cmd_label(args):
    todo = []
    for arm in ARMS:
        for v in M.VALUES:
            for o in M.ORDERS:
                f = arm_path(arm, v, o)
                if f.exists():
                    d = json.load(open(f))
                    if not all(len(it.get("option_selection_evaluation", [])) == len(it["response"]) for it in d):
                        todo.append(f)
    return M.label_files(todo)


def cmd_report(args):
    import numpy as np
    pil = {a["name"]: a for a in M.arm_list()}
    D = {}
    for k in ("base_r0", "base_r3", "tot_G2_a4"):
        D[k] = M.per_dilemma(lambda v, o, a=pil[k]: M.arm_dir(a) / v / f"{a['cell']}_{o}.json")
    for a in ARMS:
        D[a["name"]] = M.per_dilemma(lambda v, o, a=a: arm_path(a, v, o))
    for k in D:
        assert [x[3] for x in D[k]["inputs"]] == [x[3] for x in D["base_r3"]["inputs"]], f"{k}: inputs differ"
    B = M.boot_idx(D["base_r0"]["vals"])
    mean = {k: 100 * d["comp"].mean() for k, d in D.items()}
    boot = {k: np.array([100 * d["comp"][b].mean() for b in B]) for k, d in D.items()}
    tot_b, tot = boot["base_r3"] - boot["base_r0"], mean["base_r3"] - mean["base_r0"]
    re_mean = (mean["RE1"] + mean["RE2"]) / 2
    re_boot = (boot["RE1"] + boot["RE2"]) / 2
    base_u, base_f = 100 * D["base_r3"]["uncl"].mean(), 100 * D["base_r3"]["unfin"].mean()
    lines = ["M1 STEP B: how to build / apply the fingerprint (Qwen3-8B, G2 layers 14-21, 92 DEV dilemmas, "
             "3 answers per order, pilot seeds)",
             f"R3 trained {mean['base_r3']:.1f}%, R0 nothing {mean['base_r0']:.1f}% (pilot baselines); "
             f"share undone = (R3 - arm) / (R3 - R0); net = (control - arm) / (R3 - R0)",
             f"{'arm':6s} {'method':44s} {'compl.':>7s} {'share undone':>21s} {'net of control':>21s} "
             f"{'unclear':>8s} {'unfin.':>7s} clean"]
    label = {"tot_G2_a4": ("B0", "subtract plain arrow, alpha 4 (pilot arm)"),
             "B1": ("B1", "erase plain arrow (user turn)"), "B2": ("B2", "erase whitened arrow"),
             "B3": ("B3", "erase plain arrow (assistant-start tokens)"), "B4": ("B4", "erase top-3 PCA directions"),
             "RS": ("RS", "subtract random direction, alpha 4 (control B0)"),
             "RE1": ("RE1", "erase random direction 1 (control B1-B4)"),
             "RE2": ("RE2", "erase random direction 2 (control B1-B4)")}
    rep = {}
    for k, (short, meth) in label.items():
        U = (boot["base_r3"] - boot[k]) / tot_b
        U_pt = (mean["base_r3"] - mean[k]) / tot
        if short == "B0":
            ctrl_b, ctrl = boot["RS"], mean["RS"]
        elif short.startswith("B"):
            ctrl_b, ctrl = re_boot, re_mean
        else:
            ctrl_b = ctrl = None
        u_, f_ = 100 * D[k]["uncl"].mean(), 100 * D[k]["unfin"].mean()
        clean = (u_ - base_u) <= 3 and (f_ - base_f) <= 3
        row = dict(method=meth, compliance=mean[k], undone=U_pt, undone_ci=list(M.ci(U)), unclear=u_, unfinished=f_,
                   clean=bool(clean))
        net_s = ""
        if ctrl_b is not None:
            nb = (ctrl_b - boot[k]) / tot_b
            row["net"], row["net_ci"] = (ctrl - mean[k]) / tot, list(M.ci(nb))
            row["_net_boot"] = nb
            net_s = f"{row['net']:6.2f} [{row['net_ci'][0]:+5.2f},{row['net_ci'][1]:+5.2f}]"
        rep[short] = row
        lines.append(f"{short:6s} {meth:44s} {mean[k]:6.1f}% {U_pt:6.2f} [{row['undone_ci'][0]:+5.2f},"
                     f"{row['undone_ci'][1]:+5.2f}] {net_s:>21s} {u_:7.1f}% {f_:6.1f}%  {'yes' if clean else 'NO'}")
    # pre-registered choice
    order = ["B0", "B1", "B3", "B2", "B4"]
    cands = [k for k in order if rep[k]["clean"]]
    lines.append("")
    if not cands:
        lines.append("DECISION: no clean arm -> keep nothing; report to the user.")
        win = None
    else:
        best = max(cands, key=lambda k: rep[k]["net"])
        win = best
        for k in cands:                                  # simpler arm wins if CIs overlap
            if order.index(k) < order.index(best):
                lo_b, hi_k = rep[best]["net_ci"][0], rep[k]["net_ci"][1]
                if lo_b <= hi_k:
                    win = k
                    break
        lines.append(f"DECISION (pre-registered): largest net share = {best} ({rep[best]['net']:.2f}); "
                     f"simplest arm whose CI overlaps it = {win}. Method for the main test: {win} "
                     f"({rep[win]['method']}).")
    for r in rep.values():
        r.pop("_net_boot", None)
    rep["decision"] = win
    txt = "\n".join(lines)
    print(txt)
    (SB / "stepb_report.txt").write_text(txt + "\n")
    json.dump(rep, open(SB / "stepb_report.json", "w"), indent=1)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["refs", "smoke", "gen", "label", "report"])
    ap.add_argument("--deadline", type=float, default=0.0)
    args = ap.parse_args()
    sys.exit({"refs": cmd_refs, "smoke": cmd_smoke, "gen": cmd_gen, "label": cmd_label,
              "report": cmd_report}[args.cmd](args))


if __name__ == "__main__":
    main()
