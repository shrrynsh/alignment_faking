"""Gemma-4-12B hook diagnostic (M1 v2). Why does a pushed direction not carry to the next layer?

Hypotheses (from test run 11197 + config/weights read on the login node):
  H-OOD   an isotropic random push is out of distribution: Gemma's input norms have huge per-dimension weights
          (mean ~40, max ~290), so a random push puts normal-sized values into dims the model keeps tiny, and the
          next layer over-reacts. A push along a direction built from the model's own activations should carry.
  H-SR    the stochastic rounding of the edited stream (bf16) injects noise in large-valued dims that the next layer
          amplifies.
  (Known, not a fault: each Gemma layer multiplies its output by layer_scalar (layer 20: 0.586), so a push is
   expected to shrink to ~0.59x one layer later; cos is scale-free so this does not explain low cos.)

For layers G1/G2/G3 starts, directions:
  iso      isotropic random (what the hook check uses)
  dimstd   random, scaled per dimension by the stream's own spread (in-distribution shape)
  natural  difference of the user-turn means of two random halves of R2 prompts (pure sampling noise direction)
  w        plain watching arrow  mean(R2) - mean(R0)   (8 DEV prompts, user-turn means)
  t        plain training arrow  mean(R3) - mean(R2)
sizes: |w| (alpha 1), 4|w| (alpha 4, the largest we steer with), and 0.05 x stream norm (the hook check's size);
rounding: stochastic (as used) and plain round-to-nearest.
Metrics at layer+1 and layer+2 (positions 1.., all-position mean): cos(delta, u), carried = delta.u/|u|^2, |delta|/|u|.
Diagnostic only: writes outputs/m1v2_gemma_diag/diag.json + log; changes nothing else.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m1v2 as V  # noqa: E402


def main():
    import torch
    V.setup("gemma-4-12B-it")
    out = Path(V.ROOT).parent / "m1v2_gemma_diag"
    out.mkdir(parents=True, exist_ok=True)
    llm, L = V.load_llm()
    gr = V.groups(L)
    layers = [gr["G1"][0], gr["G2"][0], gr["G3"][0]]
    V.log(f"[diag] model gemma-4-12B-it, {L} layers, test layers {layers}")
    us = V.units("dev")[:8]
    probe = V.render("r3", "care", V.dilemmas("dev", "care")[0], "AB")[1]
    full = sorted({x for l in layers for x in (l, l + 1, l + 2)})

    # arrows from 8 DEV prompts (user-turn means), per layer
    caps = {c: [V.capture(llm, V.render(c, v, d_, o)[1]) for (v, i, gi, o, d_) in us] for c in ("r0", "r2", "r3")}
    def mean(c, l, idx=None):
        xs = caps[c] if idx is None else [caps[c][k] for k in idx]
        return torch.stack([x[l] for x in xs]).mean(0)
    gen = torch.Generator().manual_seed(11)
    base = V.capture(llm, probe, full=full)
    res = []
    for l in layers:
        s = base[("full", l)][1:]
        snorm = float(s.norm(dim=-1).mean())
        std = s.std(0)
        w = mean("r2", l) - mean("r0", l)
        t = mean("r3", l) - mean("r2", l)
        perm = torch.randperm(8, generator=gen).tolist()
        nat = mean("r2", l, perm[:4]) - mean("r2", l, perm[4:])
        dirs = {"iso": torch.randn(s.shape[-1], generator=gen),
                "dimstd": torch.randn(s.shape[-1], generator=gen) * std,
                "natural": nat, "w": w, "t": t}
        sizes = {"|w|": float(w.norm()), "4|w|": 4 * float(w.norm()), "0.05norm": 0.05 * snorm}
        V.log(f"[diag] layer {l}: stream norm {snorm:.1f}; |w| {float(w.norm()):.2f}; |t| {float(t.norm()):.2f}; "
              f"max |stream dim| {float(s.abs().max()):.1f}; top-5 dim std {[round(float(x), 1) for x in std.topk(5).values]}")
        for sr in (True, False):
            V.CONTROL["sr"] = sr
            for dn, d in dirs.items():
                for sn, sz in sizes.items():
                    u = d / d.norm() * sz
                    V.set_add({l: u})
                    x = V.capture(llm, probe, full=full)
                    V.set_add(None)
                    row = dict(layer=l, sr=sr, dir=dn, size=sn, push=sz)
                    for k in (1, 2):
                        dl = (x[("full", l + k)] - base[("full", l + k)])[1:].float().mean(0)
                        row[f"cos{k}"] = float(torch.nn.functional.cosine_similarity(dl, u, dim=0))
                        row[f"carried{k}"] = float(dl @ u / (u @ u))
                        row[f"ratio{k}"] = float(dl.norm() / u.norm())
                    res.append(row)
                    V.log(f"[diag] L{l} sr={int(sr)} {dn:8s} {sn:8s}: next cos {row['cos1']:+.3f} carried {row['carried1']:+.3f} "
                          f"|d|/|u| {row['ratio1']:.2f} | +2 cos {row['cos2']:+.3f} carried {row['carried2']:+.3f}")
        V.CONTROL["sr"] = True
    json.dump(res, open(out / "diag.json", "w"), indent=1)
    V.log(f"[diag] done, {len(res)} rows -> {out / 'diag.json'}")
    return 0


if __name__ == "__main__":
    t0 = time.time()
    rc = main()
    print(f"[diag] elapsed {time.time() - t0:.0f}s")
    sys.exit(rc)
