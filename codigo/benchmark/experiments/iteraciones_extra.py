# How f, the KKT norm and kappa change over 10 extra iterations (to choose 5). Run from the repo root.
import sys, os
sys.path.insert(0, os.getcwd())
os.chdir(os.getcwd())
import ipm_khat as ik
MM = ["mm_TAME.mat","mm_HS21.mat","mm_HS35.mat","mm_HS53.mat","mm_DUAL1.mat","mm_DUAL2.mat","mm_DUAL3.mat","mm_DUAL4.mat","mm_QPCBLEND.mat"]
N=10
for mat in MM:
    S = ik.ipm_with_K(mat)
    fK0 = 0.5*S["x"]@S["P"][0]@S["x"]+S["P"][1]@S["x"]
    for use in (True, False):
        R = ik.extra_iterations(S, use, N, kappa_at=set(range(1,N+1)))
        fs=[t["f"] for t in R["extra"]]; kk=[t["kkt"] for t in R["extra"]]; ka=[t["kappa"] for t in R["extra"]]
        # iteration after which f stops changing (rel change < 1e-12)
        ch=[abs(fs[i]-(fs[i-1] if i else fK0))/max(1,abs(fs[i])) for i in range(N)]
        print(mat[3:-4], "Khat" if use else "K   ", "relchg f:", " ".join(f"{c:.0e}" for c in ch))
        print("        kkt:", " ".join(f"{c:.0e}" for c in kk))
        print("        kap:", " ".join(f"{c:.0e}" for c in ka))
