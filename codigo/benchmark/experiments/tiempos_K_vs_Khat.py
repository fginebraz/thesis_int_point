# Time of one Newton solve with K vs K-hat at convergence (median of several runs),
# and time to evaluate the five criteria in one iteration.
import os, sys, json, time, timeit
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
import numpy as np
import scipy.linalg
import ipm_khat as ik

MM = ["mm_TAME.mat", "mm_HS21.mat", "mm_HS35.mat", "mm_HS53.mat", "mm_DUAL1.mat", "mm_DUAL2.mat",
      "mm_DUAL3.mat", "mm_DUAL4.mat", "mm_QPCBLEND.mat"]
NL = ["afiro", "blend", "fit1d", "fit1p", "grow7", "grow15", "grow22", "kb2", "recipe", "scagr7",
      "scsd1", "scsd6", "scsd8", "sctap1", "sctap2", "sctap3", "share2b", "stair", "stocfor1"]
PROBS = MM + [f"lp_{p}.mat" for p in NL]
OUT = os.path.join(ROOT, "benchmark/experiments/tiempos_K_vs_Khat.json")


def median_time(fn, min_total=0.5, max_reps=2000):
    """Median wall time of fn(), repeating until ~min_total seconds or max_reps calls."""
    fn()                                            # warm-up
    t = timeit.timeit(fn, number=1)
    reps = int(min(max_reps, max(5, min_total / max(t, 1e-7))))
    times = timeit.repeat(fn, number=1, repeat=reps)
    return float(np.median(times)), reps


def criteria_vectorized(mu, prev_mu, z, z_pct, tol_c=1e-5, tol_t=0.8):
    """The five criteria with numpy arrays."""
    return ((mu * z <= tol_c) & (mu < prev_mu) & (z_pct > -0.03)
            & (mu / (prev_mu + 1e-300) < tol_t) & (mu < z))


ONLY = sys.argv[1:]   # optional: run only these problems and merge them into the existing results
res = [r for r in json.load(open(OUT)) if r["mat"] not in ONLY] if ONLY else []
for mat in [m for m in PROBS if not ONLY or m in ONLY]:
    t0 = time.time()
    try:
        S = ik.ipm_with_K(mat)
    except Exception as e:                          # skip if it fails
        print(mat, "ERROR", e, flush=True)
        continue
    P, p, E = S["P"], S["p"], S["removed"]
    x, l, z = S["x"], S["lamda"], S["z"]
    rx, rl, _ = ik.residuals(P, x, l, S["mu"], z)

    K, L = ik.build_K(P, x, S["mu"], z, S["tau"], rx, rl, np.arange(p))
    mu_h = S["mu"].copy(); mu_h[E] = 0.0
    keep = np.setdiff1d(np.arange(p), E)
    rxh, rlh, _ = ik.residuals(P, x, l, mu_h, z)
    Kh, Lh = ik.build_K(P, x, mu_h, z, S["tau"], rxh, rlh, keep)

    tK, rK = median_time(lambda: scipy.linalg.solve(K, -L))
    tKh, rKh = median_time(lambda: scipy.linalg.solve(Kh, -Lh))

    # criteria at the last iteration (random inputs of the same size)
    mu, prev_mu = S["mu"], S["mu"] * 1.1
    z_pct = np.zeros(p)
    tC, _ = median_time(lambda: criteria_vectorized(mu, prev_mu, z, z_pct))

    dK, dKh = K.shape[0], Kh.shape[0]
    row = dict(mat=mat, n=S["n"], m=S["m"], p=p, n_removed=int(len(E)), dim_K=dK, dim_Khat=dKh,
               t_K=tK, t_Khat=tKh, reps_K=rK, reps_Khat=rKh,
               ratio_meas=tKh / tK, ratio_theory=(dKh / dK) ** 3,
               t_criteria=tC, criteria_over_solve=tC / tK, secs=round(time.time() - t0, 1))
    res.append(row)
    json.dump(res, open(OUT, "w"), indent=1)
    print(f"{mat:18s} dim {dK:5d}->{dKh:5d}  t_K {tK*1e3:9.3f} ms  t_Kh {tKh*1e3:9.3f} ms  "
          f"ratio {row['ratio_meas']:.2f} (theory {row['ratio_theory']:.2f})  "
          f"crit {tC*1e6:7.1f} us ({100*row['criteria_over_solve']:.3f}% of a solve)", flush=True)
