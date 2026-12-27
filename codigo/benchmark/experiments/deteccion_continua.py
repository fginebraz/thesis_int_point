# Keep applying the criteria during the 5 extra iterations with K-hat and remove what gets confirmed there.
import os, sys, json, time
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
import numpy as np
import ipm_khat as ik
import validate_benchmark as vb
from IPM_functions import create_result_dataframes, update_result_dataframes, update_active_set_mask

MM = ["mm_TAME.mat", "mm_HS21.mat", "mm_HS35.mat", "mm_HS53.mat", "mm_DUAL1.mat", "mm_DUAL2.mat",
      "mm_DUAL3.mat", "mm_DUAL4.mat", "mm_QPCBLEND.mat"]
NL = [f"lp_{x}.mat" for x in ["afiro", "blend", "fit1d", "fit1p", "grow7", "grow15", "grow22", "kb2", "recipe",
                              "scagr7", "scsd1", "scsd6", "scsd8", "sctap1", "sctap2", "sctap3", "share2b", "stair", "stocfor1"]]
OUT = os.path.join(ROOT, "benchmark/experiments/deteccion_continua")


def ipm_keep_history(mat):
    """Same as ik.ipm_with_K, but also returns the criteria history (ash) and mu history (mu_df)."""
    P = ik.load(mat); Q, c, A, b, F, d = P
    n, m, p = Q.shape[0], A.shape[0], F.shape[0]
    tol = 1e-6 if mat.startswith("lp_") else 1e-7
    f = lambda x: 0.5 * x @ Q @ x + c @ x
    x, lamda, mu, z = np.ones(n), np.zeros(m), np.ones(p), np.ones(p)
    sigma = 0.5; tau = sigma * (mu @ z) / p; allidx = np.arange(p)
    (mu_df, z_df, tau_df, mu_pct_df, z_pct_df, obj_df, maxc_df, ash, sv_df) = create_result_dataframes(n, m, p)
    mu_pct, z_pct = np.zeros(p), np.zeros(p); no_sv = np.full(n + m + p, np.nan)
    k = 0
    while k < 100:
        ik._quiet(update_result_dataframes, k, mu, z, tau, mu_pct, z_pct, f(x), np.max(mu * z),
                  n, m, p, mu_df, z_df, tau_df, mu_pct_df, z_pct_df, obj_df, maxc_df, sv_df, no_sv)
        if ik.kkt_norm(P, x, lamda, mu, z) < tol:
            break
        x, lamda, mu, z, sigma, tau, _, mu_pct, z_pct, _ = ik.newton_step(P, x, lamda, mu, z, sigma, tau, allidx, k)
        k += 1
        ash = ik._quiet(update_active_set_mask, mu, z, Q, k, tau, ash, mu_df, mu_pct, z_pct)
    return dict(P=P, n=n, m=m, p=p, k=k, x=x, lamda=lamda, mu=mu, z=z, sigma=sigma, tau=tau,
                ash=ash, mu_df=mu_df)


def confirmed(ash):
    last = ash.tail(ik.WINDOW)
    return np.array(sorted(int(c) for c in last.columns[last.sum(axis=0) >= ik.MIN_HITS]), dtype=int)


def extra_continuous(H, E0):
    """5 extra iterations with K-hat; after each one, evaluate the criteria and remove new confirmations."""
    P, p = H["P"], H["p"]; Q = P[0]
    x, lamda, mu, z = H["x"].copy(), H["lamda"].copy(), H["mu"].copy(), H["z"].copy()
    ash, mu_df = H["ash"].copy(), H["mu_df"].copy()
    E = set(E0.tolist()); mu[list(E)] = 0.0
    keep = np.array(sorted(set(range(p)) - E), dtype=int)
    sigma = H["sigma"]; tau = sigma * (mu[keep] @ z[keep]) / len(keep) if len(keep) else 0.0
    added = []
    for i in range(ik.EXTRA_ITERS):
        k = H["k"] + i + 1
        mu_df.loc[k - 1] = mu                                    # previous mu for the Tapia/decrease criteria
        x, lamda, mu, z, sigma, tau, alpha, mu_pct, z_pct, _ = ik.newton_step(P, x, lamda, mu, z, sigma, tau, keep, k - 1)
        ash = ik._quiet(update_active_set_mask, mu, z, Q, k, tau, ash, mu_df, mu_pct, z_pct)
        new = [j for j in confirmed(ash) if j not in E]
        if new:
            E |= set(new); mu[new] = 0.0; added.append((i + 1, len(new)))
            keep = np.array(sorted(set(range(p)) - E), dtype=int)
            tau = sigma * (mu[keep] @ z[keep]) / len(keep) if len(keep) else 0.0
    rx, rl, _ = ik.residuals(P, x, lamda, mu, z)
    Kf, _ = ik.build_K(P, x, mu, z, tau, rx, rl, keep)
    f = 0.5 * x @ Q @ x + P[1] @ x
    return dict(removed=np.array(sorted(E), dtype=int), kkt=ik.kkt_norm(P, x, lamda, mu, z), f=f,
                kappa=float(np.linalg.cond(Kf, 1)), added=added)


res, lines = [], []
ONLY = sys.argv[1:]   # optional: run only these problems and merge them into the existing results
if ONLY:
    res = [r for r in json.load(open(OUT + ".json")) if r["mat"] not in ONLY]
for mat in [m for m in MM + NL if not ONLY or m in ONLY]:
    t0 = time.time()
    try:
        H = ipm_keep_history(mat)
    except Exception as e:
        print(mat, "ERROR", e, flush=True); continue
    Q, c, A, b, F, d = H["P"]
    x_cl, mu_cl, _ = ik._quiet(vb.oracle, dict(Q=Q, c=c, A=A, b=b, F=F, d=d))
    r_cl = np.maximum(F @ x_cl - d, 0) / np.maximum(mu_cl, 1e-300)   # z*/mu*
    inact, act = r_cl > 100, r_cl < 0.01
    E0 = confirmed(H["ash"])
    S = dict(H, removed=E0)
    B = ik.extra_iterations(S, True, kappa_at=(99,))        # K-hat fixed after convergence
    C = extra_continuous(H, E0)
    row = dict(mat=mat, p=H["p"], mu0=int(inact.sum()),
               base=dict(removed=int(len(E0)), err=int(act[E0].sum()) if len(E0) else 0,
                         amb=int((~inact[E0] & ~act[E0]).sum()) if len(E0) else 0,
                         kkt=float(B["kkt"]), f=float(B["f"]), kappa=float(B["kappa_final"])),
               cont=dict(removed=int(len(C["removed"])),
                         err=int(act[C["removed"]].sum()) if len(C["removed"]) else 0,
                         amb=int((~inact[C["removed"]] & ~act[C["removed"]]).sum()) if len(C["removed"]) else 0,
                         kkt=float(C["kkt"]), f=float(C["f"]), kappa=C["kappa"], added=C["added"]),
               secs=round(time.time() - t0, 1))
    res.append(row); json.dump(res, open(OUT + ".json", "w"), indent=1)
    b, cc = row["base"], row["cont"]
    s = (f"{mat:18s} mu->0={row['mu0']:5d} | oficial {b['removed']:5d} elim {b['err']} err {b['amb']} amb "
         f"k1={b['kappa']:.1e} kkt={b['kkt']:.0e} | continua {cc['removed']:5d} elim {cc['err']} err {cc['amb']} amb "
         f"k1={cc['kappa']:.1e} kkt={cc['kkt']:.0e} df={abs(cc['f']-b['f'])/max(1,abs(b['f'])):.0e} "
         f"added={cc['added']} ({row['secs']}s)")
    lines.append(s); print(s, flush=True)
open(OUT + ".txt", "a" if ONLY else "w").write("\n".join(lines) + "\nDONE\n"); print("DONE")
