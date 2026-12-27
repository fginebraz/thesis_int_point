# Sensitivity to the thresholds of criterion 1 (dz/z > s) and criterion 2 (mu_k/mu_{k-1} < t).
import os, sys, json, time
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import ipm_khat as ik
import IPM_functions as ipf
import validate_benchmark as vb

OUT = os.path.join(ROOT, "benchmark", "experiments", "umbrales_sweep")
MM = ["mm_TAME.mat", "mm_HS21.mat", "mm_HS35.mat", "mm_HS53.mat", "mm_DUAL1.mat", "mm_DUAL2.mat",
      "mm_DUAL3.mat", "mm_DUAL4.mat", "mm_QPCBLEND.mat"]
NL = [f"lp_{x}.mat" for x in ["afiro", "blend", "fit1d", "grow7", "grow15", "grow22", "kb2", "recipe",
                              "scagr7", "scsd1", "scsd6", "sctap1", "share2b", "stair", "stocfor1", "fit1p"]]
S_VALS = [-0.001, -0.01, -0.03, -0.05, -0.1, -0.2, -0.5]     # criterion 1: dz/z > s   (we use -0.03)
T_VALS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]               # criterion 2: mu ratio < t (we use 0.8)
WINDOW, MIN_HITS = 4, 2
REF_MM = {d["mat"]: d for d in json.load(open(os.path.join(ROOT, "benchmark/experiments/ratio_ipm_vs_clarabel.json")))}

REC = []
_orig = ipf.update_active_set_mask


def recorder(mu, z, Q, k, tau, ash, mudf, mu_pct, z_pct, **kw):
    prev = mudf.loc[k - 1].values
    REC.append(dict(zp=np.array(z_pct, float), ratio=mu / (prev + 1e-300), c3=mu * z <= 1e-5,
                    c4=mu < prev, c5=mu < z, zero=mu == 0))
    return _orig(mu, z, Q, k, tau, ash, mudf, mu_pct, z_pct, **kw)


ik.update_active_set_mask = recorder


def marked(s, t):
    hits = 0
    for r in REC[-WINDOW:]:
        allc = (r["zp"] > s) & (r["ratio"] < t) & r["c3"] & r["c4"] & r["c5"]
        hits = hits + (r["zero"] | allc).astype(int)
    return hits >= MIN_HITS


res = []
for mat in MM + NL:
    t0 = time.time(); REC.clear()
    S = ik.ipm_with_K(mat)
    if mat.startswith("mm_"):
        cls = np.array([r["cls_cl"] for r in sorted(REF_MM[mat]["rows"], key=lambda r: r["i"])])
        mu0, z0 = cls == "mu0", cls == "z0"
    else:
        Q, c, A, b, F, d = S["P"]
        x_cl, mu_cl, _ = ik._quiet(vb.oracle, dict(Q=Q, c=c, A=A, b=b, F=F, d=d))
        r_cl = np.maximum(F @ x_cl - d, 0) / np.maximum(mu_cl, 1e-300)   # z*/mu*
        mu0, z0 = r_cl > 100, r_cl < 0.01
    assert set(np.where(marked(-0.03, 0.8))[0]) == set(S["removed"].tolist()), "replay != official"
    grid = {f"{s}|{t}": (int((marked(s, t) & mu0).sum()), int((marked(s, t) & z0).sum())) for s in S_VALS for t in T_VALS}
    res.append(dict(mat=mat, mu0=int(mu0.sum()), grid=grid))
    json.dump(res, open(OUT + ".json", "w"))
    print(mat, f"{time.time()-t0:.0f}s", flush=True)

lines = []
for grp, names in (("HS/MM", MM), ("NETLIB", NL)):
    R = [r for r in res if r["mat"] in names]
    tot = sum(r["mu0"] for r in R)
    lines.append(f"\n{grp}: {tot} restricciones con mu->0.  Celda = % identificadas / errores.  Filas: s (criterio 1), columnas: t (Tapia)")
    lines.append("s \\ t    " + "".join(f"{t:>12}" for t in T_VALS))
    for s in S_VALS:
        row = f"{s:<9}"
        for t in T_VALS:
            ok = sum(r["grid"][f"{s}|{t}"][0] for r in R); er = sum(r["grid"][f"{s}|{t}"][1] for r in R)
            row += f"{100*ok/tot:>7.1f}/{er:<4d}"
        lines.append(row)
open(OUT + ".txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
