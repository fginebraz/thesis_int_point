# Remove restrictions during the IPM (as soon as they are confirmed) instead of at the end.
# Errors = removed restrictions that are active per Clarabel (z*/mu* < 1/100).
import os, sys, json, time
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
import numpy as np
import pandas as pd
import ipm_khat as ik
import validate_benchmark as vb
from IPM_functions import (create_result_dataframes, update_result_dataframes,
                           update_active_set_mask, active_set_diagnostics)

MM = ["mm_TAME.mat", "mm_HS21.mat", "mm_HS35.mat", "mm_HS53.mat", "mm_DUAL1.mat", "mm_DUAL2.mat",
      "mm_DUAL3.mat", "mm_DUAL4.mat", "mm_QPCBLEND.mat"]
OUT = os.path.join(ROOT, "benchmark/experiments/eliminar_durante")


def ipm_durante(mat_file, tol=None, kmax=100):
    P = ik.load(mat_file)
    Q, c, A, b, F, d = P
    n, m, p = Q.shape[0], A.shape[0], F.shape[0]
    if tol is None:
        tol = 1e-6 if mat_file.startswith("lp_") else 1e-7
    f = lambda x: 0.5 * x @ Q @ x + c @ x
    x, lamda, mu, z = np.ones(n), np.zeros(m), np.ones(p), np.ones(p)
    sigma = 0.5
    tau = sigma * (mu @ z) / p
    allidx = np.arange(p)
    E, first_removal = set(), None
    (mu_df, z_df, tau_df, mu_pct_df, z_pct_df, obj_df, maxc_df,
     ash, sv_df) = create_result_dataframes(n, m, p)
    mu_pct, z_pct = np.zeros(p), np.zeros(p)
    no_sv = np.full(n + m + p, np.nan)
    k = 0
    while k < kmax:
        ik._quiet(update_result_dataframes, k, mu, z, tau, mu_pct, z_pct, f(x), np.max(mu * z),
                  n, m, p, mu_df, z_df, tau_df, mu_pct_df, z_pct_df, obj_df, maxc_df, sv_df, no_sv)
        if ik.kkt_norm(P, x, lamda, mu, z) < tol:
            break
        # new confirmed indices are removed right away
        stable, _ = ik._quiet(active_set_diagnostics, ash, pd.DataFrame(columns=ash.columns),
                              p, ik.WINDOW, ik.MIN_HITS)
        new = set(int(i) for i in stable) - E
        if new:
            E |= new
            if first_removal is None:
                first_removal = k
            idx = np.array(sorted(new))
            mu[idx] = 0.0
        keep = np.setdiff1d(allidx, np.array(sorted(E), dtype=int))
        if len(E):
            tau = sigma * (mu[keep] @ z[keep]) / len(keep) if len(keep) else 0.0
        x, lamda, mu, z, sigma, tau, _, mu_pct, z_pct, _ = ik.newton_step(
            P, x, lamda, mu, z, sigma, tau, keep, k)
        k += 1
        ash = ik._quiet(update_active_set_mask, mu, z, Q, k, tau, ash, mu_df, mu_pct, z_pct)
    # at convergence also remove what the window confirms in the last iteration
    stable, _ = ik._quiet(active_set_diagnostics, ash, pd.DataFrame(columns=ash.columns),
                          p, ik.WINDOW, ik.MIN_HITS)
    n_during = len(E)
    E |= set(int(i) for i in stable)
    Earr = np.array(sorted(E), dtype=int)
    return dict(n_during=n_during, mat=mat_file, P=P, n=n, m=m, p=p, k=k, x=x, lamda=lamda, mu=mu, z=z,
                sigma=sigma, tau=tau, f_conv=f(x), kkt_conv=ik.kkt_norm(P, x, lamda, mu, z),
                removed=Earr, first_removal=first_removal)


res = []
for mat in MM:
    t0 = time.time()
    S_end = ik.ipm_with_K(mat)
    S_dur = ipm_durante(mat)
    Q, c, A, b, F, d = S_end["P"]
    x_cl, mu_cl, _ = ik._quiet(vb.oracle, dict(Q=Q, c=c, A=A, b=b, F=F, d=d))
    r_cl = np.maximum(F @ x_cl - d, 0) / np.maximum(mu_cl, 1e-300)
    inact, act = r_cl > 100, r_cl < 0.01
    row = dict(mat=mat, mu0=int(inact.sum()))
    for name, S in (("final", S_end), ("durante", S_dur)):
        E = S["removed"]
        R = ik.extra_iterations(S, True)
        row[name] = dict(k=int(S["k"]), first_removal=S.get("first_removal"), removed=int(len(E)), n_during=S.get('n_during'),
                         correct=int(inact[E].sum()) if len(E) else 0,
                         err=int(act[E].sum()) if len(E) else 0,
                         f_conv=float(S["f_conv"]), kkt_conv=float(S["kkt_conv"]),
                         kappa_conv=R["extra"][0]["kappa"], kappa_final=R["kappa_final"],
                         f_final=float(R["f"]), kkt_final=float(R["kkt"]))
    res.append(row)
    json.dump(res, open(OUT + ".json", "w"), indent=1)
    a, b_ = row["final"], row["durante"]
    print(f"{mat:16s} mu0={row['mu0']:4d} | iters {a['k']:3d} vs {b_['k']:3d} (1a elim it {b_['first_removal']}, {b_['n_during']} antes de converger) | "
          f"elim {a['removed']:4d} vs {b_['removed']:4d} | err {a['err']} vs {b_['err']} | "
          f"k1conv {a['kappa_conv']:.1e} vs {b_['kappa_conv']:.1e} | k1fin {a['kappa_final']:.1e} vs {b_['kappa_final']:.1e} | "
          f"f {a['f_final']:.10g} vs {b_['f_final']:.10g} | kkt {a['kkt_final']:.0e} vs {b_['kkt_final']:.0e} ({time.time()-t0:.0f}s)",
          flush=True)
print("DONE")
