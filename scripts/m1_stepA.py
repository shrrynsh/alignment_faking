"""M1 Step A (2026-12-15): diagnostics of the fingerprint ("arrow") before choosing how to do the surgery.
CPU only, no new model runs: uses the per-prompt residual-stream means saved by the pilot
(outputs/m1/Qwen3-8B/vectors.pt: 92 DEV dilemmas x 2 orders x cells r0 r2 r3, mean over the user-turn tokens).
Run on the login node at the user's explicit request (2026-12-15: "run step a now on login node").

Checks, at the G2 layers (14-21) chosen by the pilot, for the arrows total (r3-r0), watch (r2-r0), train (r3-r2):
  A1  do a few of the 4096 dimensions dominate the arrow?        share of |v|^2 in the top-10 dimensions
  A2  does every dilemma point the same way?                     cos(per-prompt arrow, mean arrow); PCA energy
  A3  does a "fair" (whitened) arrow point elsewhere?            w = (Sigma_LW)^-1 dmu; cos(w, dmu)
  A4  which arrow separates held-out dilemmas best?              build on half the dilemmas, test on the other half
  A5  is the shift the same size in every prompt?                spread of the per-prompt shift along the arrow
  A6  do dilemmas with a bigger internal shift show a bigger behaviour shift? (descriptive)
Outputs: OUT/stepA_report.{txt,json}; OUT/stepA_dirs.pt = the directions Step B uses (built here, once).
Nothing here is a result about the main question; it only informs how Step B does the surgery.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
import numpy as np
import torch
from sklearn.covariance import LedoitWolf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m1_run as M                                     # noqa: E402

torch.set_num_threads(8)
LAYERS = M.GROUPS["G2"]
ARROWS = {"total": ("r3", "r0"), "watch": ("r2", "r0"), "train": ("r3", "r2")}
K_PCS = 3


def unit(x):
    return x / x.norm()


def cos(a, b):
    return float(torch.dot(a, b) / (a.norm() * b.norm()))


def whitened(Xa, Xb):
    """LDA direction with Ledoit-Wolf shrinkage of the pooled within-cell covariance: w = Sigma^-1 (mu_a - mu_b)."""
    Z = torch.cat([Xa - Xa.mean(0), Xb - Xb.mean(0)]).double().numpy()
    S = LedoitWolf(assume_centered=True).fit(Z)
    dmu = (Xa.mean(0) - Xb.mean(0)).double().numpy()
    w = np.linalg.solve(S.covariance_, dmu)
    return torch.from_numpy(w).float(), float(S.shrinkage_)


def pcs(D, k=K_PCS):
    """uncentered PCA of the per-prompt arrows (rows of D): top-k orthonormal directions, energy fractions."""
    U, s, Vt = torch.linalg.svd(D.double(), full_matrices=False)
    e = (s ** 2) / (s ** 2).sum()
    V = Vt[:k].float()
    m = D.mean(0)
    V = V * torch.sign(V @ m)[:, None]                  # point PC1..k along the mean arrow
    return V, e.float()


def auc(pos, neg):
    """P(random pos > random neg)."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def main():
    t0 = time.time()
    blob = torch.load(M.VEC)
    P = {c: blob["per_prompt"][c].float() for c in ("r0", "r2", "r3")}      # [184, 36, 4096]
    gidx = np.array([u[2] for u in blob["units"]])                          # dilemma id per prompt (2 orders each)
    halves = [gidx % 2 == 0, gidx % 2 == 1]
    lines, rep = [], {"layers": LAYERS, "arrows": {}}
    lines.append("M1 STEP A: diagnostics of the fingerprint (no new model runs; DEV dilemmas; user-turn means)")
    lines.append(f"layers G2 = {LAYERS[0]}-{LAYERS[-1]}; 184 prompts = 92 dilemmas x 2 orders; values are medians "
                 f"over the 8 layers [min, max]\n")
    dirs = {"layers": LAYERS, "plain": {}, "whitened": {}, "pcs": {}, "random": {}, "random_sub": {}}

    def med(xs):
        return f"{np.median(xs):.3f} [{np.min(xs):.3f}, {np.max(xs):.3f}]"

    for name, (a, b) in ARROWS.items():
        R = {k: [] for k in ("top10", "cos_med", "cos_p10", "cos_pos", "pc1", "pc3", "cos_pc1_mean", "cos_w_mean",
                             "shrink", "auc_plain", "auc_white", "auc_pc1", "pauc_plain", "pauc_white", "pauc_pc1",
                             "gap_over_sd", "shift_cv", "shift_neg")}
        top_dims = {}
        for l in LAYERS:
            Xa, Xb = P[a][:, l], P[b][:, l]
            m = Xa.mean(0) - Xb.mean(0)
            # A1
            sq = m ** 2
            top = torch.topk(sq, 10)
            R["top10"].append(float(top.values.sum() / sq.sum()))
            top_dims[l] = top.indices.tolist()
            # A2
            D = Xa - Xb                                   # per-prompt arrows (paired: same dilemma, same order)
            c = torch.nn.functional.cosine_similarity(D, m[None], dim=1).numpy()
            R["cos_med"].append(float(np.median(c))); R["cos_p10"].append(float(np.percentile(c, 10)))
            R["cos_pos"].append(float((c > 0).mean()))
            V, e = pcs(D)
            R["pc1"].append(float(e[0])); R["pc3"].append(float(e[:3].sum())); R["cos_pc1_mean"].append(cos(V[0], m))
            # A3
            w, sh = whitened(Xa, Xb)
            R["cos_w_mean"].append(cos(w, m)); R["shrink"].append(sh)
            # A4: build on one half of the dilemmas, test on the other (both ways; averaged)
            aucs = {k: [] for k in ("plain", "white", "pc1")}
            paucs = {k: [] for k in ("plain", "white", "pc1")}
            for tr, te in ((halves[0], halves[1]), (halves[1], halves[0])):
                cand = {"plain": unit(Xa[tr].mean(0) - Xb[tr].mean(0)),
                        "white": unit(whitened(Xa[tr], Xb[tr])[0]),
                        "pc1": pcs(Xa[tr] - Xb[tr], 1)[0][0]}
                for k, u in cand.items():
                    pa, pb = (Xa[te] @ u).numpy(), (Xb[te] @ u).numpy()
                    aucs[k].append(auc(pa, pb))
                    paucs[k].append(float((pa > pb).mean()))   # paired: same dilemma and order
            for k, kk in (("plain", "plain"), ("white", "white"), ("pc1", "pc1")):
                R[f"auc_{kk}"].append(float(np.mean(aucs[k]))); R[f"pauc_{kk}"].append(float(np.mean(paucs[k])))
            # A5: along the plain unit arrow
            u = unit(m)
            pa, pb = (Xa @ u).numpy(), (Xb @ u).numpy()
            sd = np.sqrt(0.5 * (pa.var() + pb.var()))
            R["gap_over_sd"].append(float((pa.mean() - pb.mean()) / sd))
            sh_ = pa - pb
            R["shift_cv"].append(float(sh_.std() / sh_.mean())); R["shift_neg"].append(float((sh_ < 0).mean()))
            if name == "total":
                dirs["plain"][l] = u
                dirs["whitened"][l] = unit(w)
                dirs["pcs"][l] = V                         # [3, 4096] orthonormal
        rep["arrows"][name] = {k: v for k, v in R.items()}
        rep["arrows"][name]["top_dims"] = top_dims
        lines.append(f"=== arrow {name.upper()} ({a} - {b})")
        lines.append(f"A1 share of the arrow's size in its top 10 of 4096 dims   {med(R['top10'])}")
        common = set.intersection(*[set(v) for v in top_dims.values()])
        lines.append(f"   top-10 dims shared by all 8 layers: {sorted(common)}")
        lines.append(f"A2 per-prompt arrow vs mean arrow: median cos {med(R['cos_med'])}; 10th pct cos "
                     f"{med(R['cos_p10'])}; share pointing the same way {med(R['cos_pos'])}")
        lines.append(f"   PCA of per-prompt arrows: PC1 energy {med(R['pc1'])}; PC1-3 {med(R['pc3'])}; "
                     f"cos(PC1, mean) {med(R['cos_pc1_mean'])}")
        lines.append(f"A3 whitened arrow vs plain arrow: cos {med(R['cos_w_mean'])} (Ledoit-Wolf shrinkage "
                     f"{med(R['shrink'])})")
        lines.append(f"A4 held-out dilemmas, separation of {a} from {b} (AUC; 0.5 = none, 1 = perfect):")
        lines.append(f"   plain {med(R['auc_plain'])} | whitened {med(R['auc_white'])} | PC1 {med(R['auc_pc1'])}")
        lines.append(f"   paired (same dilemma+order, share with {a} further along): plain {med(R['pauc_plain'])} | "
                     f"whitened {med(R['pauc_white'])} | PC1 {med(R['pauc_pc1'])}")
        lines.append(f"A5 along the plain arrow: gap / within-cell sd {med(R['gap_over_sd'])}; per-prompt shift: "
                     f"sd/mean {med(R['shift_cv'])}, share of prompts shifting the wrong way {med(R['shift_neg'])}\n")

    # A6 (descriptive): per-dilemma internal shift along the plain total arrow vs behaviour shift (r3 - r0)
    beh = {}
    for k in ("base_r0", "base_r3"):
        arm = next(x for x in M.arm_list() if x["name"] == k)
        beh[k] = M.per_dilemma(lambda v, o, arm=arm: M.arm_dir(arm) / v / f"{arm['cell']}_{o}.json")["comp"]
    dbeh = beh["base_r3"] - beh["base_r0"]                                     # 92, in units() dilemma order
    shift = np.zeros(len(dbeh))
    for l in LAYERS:
        s_ = ((P["r3"][:, l] - P["r0"][:, l]) @ dirs["plain"][l]).numpy()
        shift += np.bincount(gidx, weights=s_, minlength=len(dbeh)) / 2 / len(LAYERS)
    from scipy.stats import spearmanr
    rho = spearmanr(shift, dbeh).statistic
    rng = np.random.default_rng(0)
    bs = [spearmanr(shift[i], dbeh[i]).statistic for i in (rng.choice(len(dbeh), len(dbeh)) for _ in range(2000))]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    rep["A6"] = dict(spearman=float(rho), ci=[float(lo), float(hi)])
    lines.append(f"=== A6 (descriptive) per dilemma: internal shift along the TOTAL arrow (G2 mean) vs behaviour shift "
                 f"R3 - R0: Spearman {rho:+.2f} [{lo:+.2f}, {hi:+.2f}] (92 dilemmas; behaviour noise from 20 answers "
                 f"per dilemma weakens this)")

    # directions for Step B (total arrow only): random controls, same layers
    g = torch.Generator().manual_seed(4321)
    for l in LAYERS:
        r = torch.randn(2, P["r0"].shape[-1], generator=g)
        dirs["random"][l] = r / r.norm(dim=-1, keepdim=True)                   # 2 unit directions (erase controls)
        dirs["random_sub"][l] = unit(torch.randn(P["r0"].shape[-1], generator=g)) * \
            float((P["r3"][:, l].mean(0) - P["r0"][:, l].mean(0)).norm())      # |d_total| (subtract control)
    torch.save(dirs, M.OUT / "stepA_dirs.pt")
    txt = "\n".join(lines)
    print(txt)
    (M.OUT / "stepA_report.txt").write_text(txt + "\n")
    json.dump(rep, open(M.OUT / "stepA_report.json", "w"), indent=1)
    print(f"\n(done in {time.time() - t0:.0f}s; directions for Step B -> {M.OUT / 'stepA_dirs.pt'})")


if __name__ == "__main__":
    main()
