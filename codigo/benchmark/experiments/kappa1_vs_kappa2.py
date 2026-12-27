# kappa_1 and kappa_2 of K and K-hat at convergence and after the 5 extra iterations (appendix table).
import os, sys, json, time
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import ipm_khat as ik

OUT = os.path.join(ROOT, "benchmark", "experiments", "kappa1_vs_kappa2")
MM = ["TAME", "HS21", "HS35", "HS53", "DUAL1", "DUAL2", "DUAL3", "DUAL4", "QPCBLEND"]
NL = ["AFIRO", "BLEND", "FIT1D", "FIT1P", "GROW7", "GROW15", "GROW22", "KB2", "RECIPE", "SCAGR7", "SCSD1", "SCSD6", "SCSD8",
      "SCTAP1", "SCTAP2", "SCTAP3", "SHARE2B", "STAIR", "STOCFOR1"]
NLREF = {r["name"]: r for r in json.load(open(os.path.join(ROOT, "benchmark/experiments/netlib_official.json")))}


def kappas(M):
    asym = float(np.abs(M - M.T).max() / max(np.abs(M).max(), 1e-300))
    k1 = float(np.linalg.cond(M, 1))
    w = np.abs(np.linalg.eigvalsh((M + M.T) / 2))
    k2 = float(w.max() / w.min()) if w.min() > 0 else float("inf")
    k2svd = float(np.linalg.cond(M, 2)) if M.shape[0] <= 1500 else None
    return dict(k1=k1, k2=k2, k2svd=k2svd, asym=asym, dim=M.shape[0])


def run(mat):
    S = ik.ipm_with_K(mat)
    P, p, E = S["P"], S["p"], S["removed"]
    out = {}
    for use_khat in (False, True):
        x, l, mu, z = S["x"].copy(), S["lamda"].copy(), S["mu"].copy(), S["z"].copy()
        sigma, allidx = S["sigma"], np.arange(p)
        keep = np.setdiff1d(allidx, E) if (use_khat and len(E)) else allidx
        if use_khat and len(E): mu[E] = 0.0
        tau = sigma * (mu[keep] @ z[keep]) / len(keep) if len(keep) else 0.0
        conv = None
        for i in range(ik.EXTRA_ITERS):
            x, l, mu, z, sigma, tau, _, _, _, K = ik.newton_step(P, x, l, mu, z, sigma, tau, keep, S["k"] + i)
            if i == 0: conv = kappas(K)
        rx, rl, _ = ik.residuals(P, x, l, mu, z)
        Kf, _ = ik.build_K(P, x, mu, z, tau, rx, rl, keep)
        out["Kh" if use_khat else "K"] = dict(conv=conv, final=kappas(Kf))
    return dict(n_removed=int(len(E)), **out)


if __name__ == "__main__":
    ONLY = sys.argv[1:]   # optional: run only these problems (e.g. SCSD8) and merge them into the existing results
    res = json.load(open(OUT + ".json")) if ONLY else {}
    order = MM + NL
    for name in [p for p in order if not ONLY or p in ONLY]:
        mat = ("mm_" + name if name in MM else "lp_" + name.lower()) + ".mat"
        t0 = time.time(); res[name] = run(mat); res[name]["secs"] = round(time.time() - t0)
        if name in NLREF:   # check: same kappa_1 as netlib_official.json
            r = NLREF[name]
            res[name]["check_k1_conv_K"] = res[name]["K"]["conv"]["k1"] / r["K"]["kappa1"]
        json.dump(res, open(OUT + ".json", "w"), indent=1)
        print(name, res[name]["secs"], "s", flush=True)
    res = {k: res[k] for k in order if k in res}
    f = lambda v: f"{v:9.2e}"
    L = ["problema  matriz  momento  |   kappa1    kappa2   k1/k2  | k2(svd)/k2"]
    for name, r in res.items():
        for M in ("K", "Kh"):
            for when, lab in (("conv", "conv"), ("final", "tras5")):
                d = r[M][when]
                chk = f"{d['k2svd']/d['k2']:.3f}" if d["k2svd"] else "   -"
                L.append(f"{name:9s} {M:3s}   {lab:6s}   | {f(d['k1'])} {f(d['k2'])} {d['k1']/d['k2']:7.2f} | {chk}")
    open(OUT + ".txt", "w").write("\n".join(L) + "\n"); print("DONE")
