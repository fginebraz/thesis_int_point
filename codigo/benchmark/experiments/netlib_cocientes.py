# Clarabel ratios z*/mu* for every NETLIB restriction and which ones we remove (NETLIB ratio figure).
import os, sys, json
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
import numpy as np
import ipm_khat as ik
import validate_benchmark as vb

PROBS = ["afiro", "blend", "fit1d", "fit1p", "grow7", "grow15", "grow22", "kb2", "recipe", "scagr7",
         "scsd1", "scsd6", "scsd8", "sctap1", "sctap2", "sctap3", "share2b", "stair", "stocfor1"]
OUT = os.path.join(ROOT, "benchmark/experiments/netlib_cocientes.json")
res = []
ONLY = sys.argv[1:]   # optional: run only these problems and merge them into the existing results
if ONLY:
    res = [r for r in json.load(open(OUT)) if r["name"].lower() not in ONLY]
for name in [p for p in PROBS if not ONLY or p in ONLY]:
    S = ik.ipm_with_K(f"lp_{name}.mat")
    Q, c, A, b, F, d = S["P"]
    x_cl, mu_cl, _ = ik._quiet(vb.oracle, dict(Q=Q, c=c, A=A, b=b, F=F, d=d))
    r = np.maximum(F @ x_cl - d, 0) / np.maximum(mu_cl, 1e-300)   # z*/mu*
    rem = np.zeros(len(r), bool); rem[np.asarray(S["removed"], dtype=int)] = True
    res.append(dict(name=name.upper(), r_cl=r.tolist(), removed=rem.tolist()))
    json.dump(res, open(OUT, "w"))
    print(name, len(r), int((r > 100).sum()), int(((r >= .01) & (r <= 100)).sum()), int(rem.sum()), flush=True)
print("DONE", flush=True)
