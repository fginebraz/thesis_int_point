# NETLIB with b = 0 as in Montiel (appendix table).
import os, sys, json
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
import numpy as np
import ipm_khat as ik
import validate_benchmark as vb

PROBS = ["afiro", "blend", "scagr7", "stocfor1", "share2b", "sctap1", "scsd1", "scsd6", "recipe", "grow7"]
OUT = os.path.join(ROOT, "benchmark/experiments/netlib_b0.json")
_load = ik.load
def load_b0(mat):
    Q, c, A, b, F, d = _load(mat)
    return Q, c, A, np.zeros_like(b), F, d
ik.load = load_b0

res = []
for name in PROBS:
    S = ik.ipm_with_K(f"lp_{name}.mat")
    Q, c, A, b, F, d = S["P"]
    x_cl, mu_cl, _ = ik._quiet(vb.oracle, dict(Q=Q, c=c, A=A, b=b, F=F, d=d))
    f_cl = float(0.5 * x_cl @ Q @ x_cl + c @ x_cl)
    r = np.maximum(F @ x_cl - d, 0) / np.maximum(mu_cl, 1e-300)   # z*/mu*
    mu0, act = r > 100, r < 0.01
    E = np.asarray(S["removed"], dtype=int)
    row = dict(name=name.upper(), n=S["n"], m=S["m"], f_clarabel=f_cl, n_mu0=int(mu0.sum()), n_amb_total=int((~mu0 & ~act).sum()),
               n_removed=int(len(E)), n_err=int(act[E].sum()) if len(E) else 0,
               n_amb=int((~mu0[E] & ~act[E]).sum()) if len(E) else 0)
    res.append(row); json.dump(res, open(OUT, "w"), indent=1)
    print(row, flush=True)
print("DONE", flush=True)
