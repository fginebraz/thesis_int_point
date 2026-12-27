# Criteria tables of section 4.2.5 from criterios_ablacion.json and criterios_por_iteracion/*.npz.
import sys, os, json, glob
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
ab = json.load(open(os.path.join(D, "criterios_ablacion.json")))
grp = lambda m: "HS/MM" if m.startswith("mm_") else "NETLIB"

print("tab:ablacion   (% = identificadas / mu->0 ; err = activas marcadas ; amb = zona ambigua marcadas)")
for g in ("HS/MM", "NETLIB"):
    rows = [r for r in ab if grp(r["mat"]) == g]
    tot = sum(r["mu0"] for r in rows)
    print(f"  {g}: {tot} restricciones con mu->0")
    for cfg in rows[0]["cfg"]:
        ok = sum(r["cfg"][cfg]["ok"] for r in rows); err = sum(r["cfg"][cfg]["err"] for r in rows)
        amb = sum(r["cfg"][cfg].get("amb", 0) for r in rows)
        print(f"    {cfg:32s} {100*ok/tot:5.1f}%  err {err:5d}  amb {amb}")

print("\ntab:si_por_criterio  (% de iteraciones en que coincide con Clarabel, solo donde mu_i z_i <= 1e-5)")
print("tab:unico_criterio   (pares iteracion-restriccion en que falla un solo criterio)")
acc = {}
for f in sorted(glob.glob(os.path.join(D, "criterios_por_iteracion", "*.npz"))):
    z = np.load(f); C, mu0, z0 = z["C"], z["mu0"], z["z0"]
    g = grp(os.path.basename(f))
    nfail = (~C).sum(axis=2)
    for cls, mask in (("mu0", mu0), ("activas", z0)):
        a = acc.setdefault((g, cls), dict(n=0, agree=np.zeros(5), all5=0, only=np.zeros(5, int)))
        Cm = C[:, mask, :]; c3 = Cm[:, :, 2]
        a["n"] += int(c3.sum())
        for c in range(5):
            hit = Cm[:, :, c][c3]
            a["agree"][c] += hit.sum() if cls == "mu0" else (~hit).sum()
        allp = Cm.all(axis=2)[c3]
        a["all5"] += allp.sum() if cls == "mu0" else (~allp).sum()
        nf = nfail[:, mask]
        for c in range(5):
            a["only"][c] += int(((nf == 1) & ~Cm[:, :, c]).sum())
for (g, cls), a in sorted(acc.items()):
    pct = [100 * a["agree"][c] / a["n"] for c in (0, 1, 3, 4)]
    print(f"  {g:6s} {cls:8s} n={a['n']:6d}  (1) {pct[0]:5.1f} (2) {pct[1]:5.1f} (4) {pct[2]:5.1f} (5) {pct[3]:5.1f}"
          f"  cinco {100*a['all5']/a['n']:5.1f} | solo falla: {a['only'].tolist()}")
