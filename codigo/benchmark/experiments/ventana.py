# Window 2 of 4 vs 1 of 1 (all five criteria only in the last iteration) and 1 of 4.
import os, sys, json, time
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
import numpy as np
import ipm_khat as ik
import validate_benchmark as vb

MM = ["mm_TAME.mat", "mm_HS21.mat", "mm_HS35.mat", "mm_HS53.mat", "mm_DUAL1.mat", "mm_DUAL2.mat",
      "mm_DUAL3.mat", "mm_DUAL4.mat", "mm_QPCBLEND.mat"]
NL = [f"lp_{x}.mat" for x in ["afiro", "blend", "fit1d", "fit1p", "grow7", "grow15", "grow22", "kb2", "recipe",
                              "scagr7", "scsd1", "scsd6", "scsd8", "sctap1", "sctap2", "sctap3", "share2b", "stair", "stocfor1"]]
CONFIGS = {"2 de 4 (oficial)": (4, 2), "1 de 1 (sin ventana)": (1, 1), "1 de 4": (4, 1)}
OUT = os.path.join(ROOT, "benchmark/experiments/ventana")
res, lines = [], []
ONLY = sys.argv[1:]   # optional: run only these problems and merge them into the existing results
if ONLY:
    res = [r for r in json.load(open(OUT + ".json")) if r["mat"] not in ONLY]
for mat in [m for m in MM + NL if not ONLY or m in ONLY]:
    t0 = time.time(); row = dict(mat=mat, cfg={})
    for name, (w, h) in CONFIGS.items():
        ik.WINDOW, ik.MIN_HITS = w, h
        S = ik.ipm_with_K(mat)
        if "inactive" not in row:
            Q, c, A, b, F, d = S["P"]
            x_cl, mu_cl, _ = ik._quiet(vb.oracle, dict(Q=Q, c=c, A=A, b=b, F=F, d=d))
            r_cl = np.maximum(F @ x_cl - d, 0) / np.maximum(mu_cl, 1e-300)   # z*/mu*
            inact, act = r_cl > 100, r_cl < 0.01
            row["inactive"] = int(inact.sum())
        E = S["removed"]
        err = int(act[E].sum()) if len(E) else 0
        amb = int((~inact[E] & ~act[E]).sum()) if len(E) else 0
        kkt = float(ik.extra_iterations(S, True, kappa_at=())["kkt"]) if len(E) else None
        row["cfg"][name] = dict(removed=int(len(E)), err=err, amb=amb, kkt_khat=kkt)
    ik.WINDOW, ik.MIN_HITS = 4, 2
    res.append(row); json.dump(res, open(OUT + ".json", "w"), indent=1)
    s = f"{mat:20s} mu->0={row['inactive']:5d} | " + " | ".join(
        f"{k}: {v['removed']:5d} elim, {v['err']} err, kkt {v['kkt_khat'] if v['kkt_khat'] is None else format(v['kkt_khat'], '.0e')}"
        for k, v in row["cfg"].items()) + f"  ({time.time()-t0:.0f}s)"
    lines.append(s); print(s, flush=True)
open(OUT + ".txt", "a" if ONLY else "w").write("\n".join(lines) + "\nDONE\n"); print("DONE")
