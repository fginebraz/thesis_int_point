# Condition numbers of our K / K-hat vs Montiel's reduced system K_M and his preconditioners A, B, C,
# all evaluated at the iterates of our IPM.
import os, sys, json, time, warnings
import numpy as np
warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import ipm_khat as ik

OUT = os.path.join(ROOT, "benchmark", "experiments", "montiel_precond")


def kap2(S):
    w = np.abs(np.linalg.eigvalsh((S + S.T) / 2))
    return float(w.max() / w.min()) if w.min() > 0 else float("inf")


def montiel(P, mu, z):
    Q, c, A, b, F, d = P
    n, m = Q.shape[0], A.shape[0]
    G = Q + F.T @ np.diag(mu / z) @ F
    KM = np.block([[G, A.T], [A, np.zeros((m, m))]])
    out = dict(kM1=float(np.linalg.cond(KM, 1)), kM2=kap2(KM))
    if m == 0:                                   # no equalities: K_M = G and every preconditioner is chol(G) -> kappa 1
        out.update(kA=1.0, kB=1.0, kC=1.0, kK11=float(np.linalg.cond(G, 1)))
        return out
    par = np.linalg.norm(A, np.inf) ** 2 / np.linalg.norm(G, np.inf)
    K11 = G + A.T @ A / par
    out["kK11"] = float(np.linalg.cond(K11, 1))      # the block he factors with chol
    try:
        L11 = np.linalg.cholesky(K11)
    except np.linalg.LinAlgError:
        return out
    L22 = np.sqrt(par) * np.eye(m)
    for name, L12 in (("A", np.zeros((n, m))), ("B", A.T / np.sqrt(par)), ("C", -A.T / np.sqrt(par))):
        LP = np.block([[L11, L12], [np.zeros((m, n)), L22]])
        X = np.linalg.solve(LP, KM)                 # LP^{-1} K_M
        S = np.linalg.solve(LP, X.T).T              # LP^{-1} K_M LP^{-T}
        out["k" + name] = kap2(S)
    return out


def ours(P, x, l, mu, z, tau, keep):
    rx, rl, _ = ik.residuals(P, x, l, mu, z)
    K, _ = ik.build_K(P, x, mu, z, tau, rx, rl, keep)
    return dict(kK1=float(np.linalg.cond(K, 1)), kK2=kap2(K))


def run(mat):
    t0 = time.time()
    S = ik.ipm_with_K(mat)                       # for the removed set E and k
    P = S["P"]; p = S["p"]; allidx = np.arange(p)
    Q, c, A, b, F, d = P
    n, m = Q.shape[0], A.shape[0]
    # replay our IPM storing every iterate (same steps as ipm_with_K)
    x, l, mu, z = np.ones(n), np.zeros(m), np.ones(p), np.ones(p)
    sigma = 0.5; tau = sigma * (mu @ z) / p
    rows = []
    for k in range(S["k"] + 1):
        r = dict(phase="ipm", it=k, kkt=ik.kkt_norm(P, x, l, mu, z))
        r.update(ours(P, x, l, mu, z, tau, allidx)); r.update(montiel(P, mu, z))
        rows.append(r)
        if k == S["k"]:
            break
        x, l, mu, z, sigma, tau, *_ = ik.newton_step(P, x, l, mu, z, sigma, tau, allidx, k)
    x0, l0, mu0, z0, s0, t0_ = x, l, mu, z, sigma, tau
    E = S["removed"]
    for use_khat in (False, True):
        x, l, mu, z, sigma, tau = x0.copy(), l0.copy(), mu0.copy(), z0.copy(), s0, t0_
        keep = allidx
        if use_khat and len(E):
            mu[E] = 0.0; keep = np.setdiff1d(allidx, E)
            tau = sigma * (mu[keep] @ z[keep]) / len(keep) if len(keep) else 0.0
        for i in range(ik.EXTRA_ITERS):
            x, l, mu, z, sigma, tau, *_ = ik.newton_step(P, x, l, mu, z, sigma, tau, keep, S["k"] + i)
            r = dict(phase="extra_Khat" if use_khat else "extra_K", it=S["k"] + i + 1, kkt=ik.kkt_norm(P, x, l, mu, z))
            r.update(ours(P, x, l, mu, z, tau, keep)); r.update(montiel(P, mu, np.maximum(z, 1e-300)))
            rows.append(r)
    return dict(name=mat, n=n, m=m, p=p, k=S["k"], n_removed=len(E), rows=rows, secs=round(time.time() - t0, 1))


if __name__ == "__main__":
    probs = sys.argv[1:] or ["mm_TAME.mat", "mm_HS21.mat", "mm_HS35.mat", "mm_HS53.mat", "mm_DUAL1.mat",
                             "mm_DUAL2.mat", "mm_DUAL3.mat", "mm_DUAL4.mat", "mm_QPCBLEND.mat",
                             "lp_afiro.mat", "lp_blend.mat", "lp_kb2.mat", "lp_recipe.mat", "lp_share2b.mat",
                             "lp_scagr7.mat", "lp_stocfor1.mat", "lp_grow7.mat"]
    res = []
    f = lambda v: f"{v:8.1e}" if v is not None else "     ---"
    with open(OUT + ".txt", "w") as T:
        for mat in probs:
            R = run(mat); res.append(R)
            json.dump(res, open(OUT + ".json", "w"))
            T.write(f"\n{mat}  n={R['n']} m={R['m']} p={R['p']} iters={R['k']} removed={R['n_removed']} ({R['secs']}s)\n")
            T.write("  phase       it   kkt      | K(k1)    K(k2)    | KM(k1)   KM(k2)   | precA    precB    precC\n")
            for r in R["rows"]:
                T.write(f"  {r['phase']:10s} {r['it']:3d} {r['kkt']:8.1e} | {f(r['kK1'])} {f(r['kK2'])} | "
                        f"{f(r['kM1'])} {f(r['kM2'])} | {f(r.get('kA'))} {f(r.get('kB'))} {f(r.get('kC'))}\n")
            T.flush(); print(mat, "done", R["secs"], flush=True)
    print("DONE")
