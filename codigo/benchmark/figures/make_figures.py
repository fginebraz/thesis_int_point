"""Figures used in the thesis. Run from the repo root: python benchmark/figures/make_figures.py"""
import os, sys, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "benchmark", "figures")
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import ipm_khat as ik
from IPM_functions import create_result_dataframes, update_result_dataframes, update_active_set_mask

# colors
BLUE, ORANGE, GRAY, GREEN = "#2a78d6", "#eb6834", "#8a8984", "#1f9a5e"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 10,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.bbox": "tight",
})


def ipm_history(mat):
    """Same IPM as ik.ipm_with_K, but keeps mu, z and the per-iteration criteria mask."""
    P = ik.load(mat); Q, c, A, b, F, d = P
    n, m, p = Q.shape[0], A.shape[0], F.shape[0]
    x, lamda, mu, z = np.ones(n), np.zeros(m), np.ones(p), np.ones(p)
    sigma = 0.5; tau = sigma * (mu @ z) / p; allidx = np.arange(p)
    (mu_df, z_df, tau_df, mu_pct_df, z_pct_df, obj_df, maxc_df, ash, sv_df) = create_result_dataframes(n, m, p)
    mu_pct, z_pct = np.zeros(p), np.zeros(p); no_sv = np.full(n + m + p, np.nan)
    MU, Z = [mu.copy()], [z.copy()]
    k = 0
    while k < 100:
        ik._quiet(update_result_dataframes, k, mu, z, tau, mu_pct, z_pct, 0.0, 0.0, n, m, p,
                  mu_df, z_df, tau_df, mu_pct_df, z_pct_df, obj_df, maxc_df, sv_df, no_sv)
        if ik.kkt_norm(P, x, lamda, mu, z) < 1e-7:
            break
        x, lamda, mu, z, sigma, tau, _, mu_pct, z_pct, _ = ik.newton_step(P, x, lamda, mu, z, sigma, tau, allidx, k)
        k += 1
        ash = ik._quiet(update_active_set_mask, mu, z, Q, k, tau, ash, mu_df, mu_pct, z_pct)
        MU.append(mu.copy()); Z.append(z.copy())
    S = ik.ipm_with_K(mat)
    flags = ash.astype(float).reindex(range(k + 1)).fillna(0).values  # rows: iteration, cols: i
    return np.array(MU), np.array(Z), flags, set(S["removed"].tolist())


# same font and width as the thesis (\textwidth = 6.5in)
TEXTWIDTH_IN = 355.65901 / 72.27   # \textwidth of the ITAM template (pt -> in)
LATEX_RC = {
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11, "legend.fontsize": 10,
    "xtick.labelsize": 10, "ytick.labelsize": 10,
}


def save_latex(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=220)
    plt.close(fig)


def fig_mu_z_tres_casos(mat="mm_QPCBLEND.mat", missed_idx=5, active_idx=45):
    """mu_i and z_i in three QPCBLEND restrictions: (a) removed, (b) mu_i -> 0 but not marked (index 5),
    (c) active (index 45)."""
    MU, Z, flags, E = ipm_history(mat)
    it = np.arange(MU.shape[0]); last = it[-1]
    cases = [(r"(a) $\mu_i \to 0$, se elimina", sorted(E)[0]),
             (r"(b) $\mu_i \to 0$, no se marca", missed_idx),
             (r"(c) activa, $z_i \to 0$", active_idx)]
    with plt.rc_context({**LATEX_RC, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.labelsize": 9,
                                 "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                                 "xtick.major.size": 2.5, "ytick.major.size": 2.5}):
        fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH_IN, 2.25), sharey=True)
        for ax, (tag, i) in zip(axes, cases):
            ax.plot(it, Z[:, i], color=ORANGE, ls="--", lw=0.8)
            ax.plot(it, MU[:, i], color=BLUE, lw=0.8)
            hit = flags[: len(it), i] > 0
            ax.plot(it[hit], MU[hit, i], "o", ms=2.8, color=BLUE, mec=SURF, mew=0.5, zorder=3)
            # direct labels at the end of each line
            close = abs(np.log10(MU[-1, i] / Z[-1, i])) < 0.8      # labels would overlap
            dy_mu, dy_z = ((-6, 6) if MU[-1, i] < Z[-1, i] else (6, -6)) if close else (0, 0)
            ax.annotate(r"$\mu_i$", (last, MU[-1, i]), xytext=(4, dy_mu), textcoords="offset points",
                        va="center", fontsize=9, color=INK)
            ax.annotate(r"$z_i$", (last, Z[-1, i]), xytext=(4, dy_z), textcoords="offset points",
                        va="center", fontsize=9, color=INK)
            ax.text(0.5, -0.42, tag, transform=ax.transAxes, fontsize=9, color=INK, ha="center", va="top")
            ax.set_yscale("log"); ax.set_xlabel(r"Iteraci$\acute{\mathrm{o}}$n del IPM")
            ax.set_xticks(range(0, len(it), 5)); ax.set_xlim(0, last + 0.5)
            ax.set_ylim(1e-10, 1e2); ax.set_yticks([1e-9, 1e-6, 1e-3, 1e0])
            ax.grid(which="minor", visible=False); ax.grid(axis="x", visible=False); ax.grid(axis="y", lw=0.4)
            ax.tick_params(which="minor", length=0)
        fig.tight_layout(w_pad=2.2)
        save_latex(fig, "fig_mu_z_tres_casos")


def _dumbbell(ax, names, kK, kKh, title):
    y = np.arange(len(names))[::-1]
    for yy, a, b in zip(y, kK, kKh):
        if b is not None:
            if abs(np.log10(a / b)) > 0.3:   # arrow from K to K-hat (skip when they coincide)
                ax.annotate("", xy=(b, yy), xytext=(a, yy), zorder=1,
                            arrowprops=dict(arrowstyle="-|>", color="#b4b3ae", lw=1.0,
                                            mutation_scale=7, shrinkA=3.5, shrinkB=3.5))
            ax.plot(b, yy, "o", ms=4, color=GREEN, zorder=3)
        ax.plot(a, yy, "o", ms=4, color=BLUE, zorder=2)
    ax.set_xscale("log"); ax.set_yticks(y); ax.set_yticklabels(names)
    ax.set_title(title, color=INK); ax.grid(axis="y", visible=False); ax.grid(axis="x", lw=0.4)
    ax.grid(which="minor", visible=False); ax.tick_params(which="minor", length=0)
    ax.tick_params(axis="y", length=0)


def fig_kappa_dumbbell(which=("mmhs", "netlib")):
    """kappa(K) vs kappa(K-hat) at convergence and after 5 extra iterations (HS/MM and NETLIB)."""
    import json
    small = dict(LATEX_RC, **{"xtick.labelsize": 8, "ytick.labelsize": 8, "axes.titlesize": 9,
                              "axes.linewidth": 0.6, "xtick.major.width": 0.6, "xtick.major.size": 2.5})
    # MM/HS
    rows, nrows = [], []
    mm = ["mm_TAME.mat", "mm_HS21.mat", "mm_HS35.mat", "mm_HS53.mat", "mm_DUAL1.mat",
          "mm_DUAL2.mat", "mm_DUAL3.mat", "mm_DUAL4.mat", "mm_QPCBLEND.mat"]
    for mat in (mm if "mmhs" in which else []):
        S = ik.ipm_with_K(mat)
        RK = ik.extra_iterations(S, False); RH = ik.extra_iterations(S, True)
        rows.append((mat[3:-4], RK["extra"][0]["kappa"], RH["extra"][0]["kappa"], RK["kappa_final"], RH["kappa_final"]))
    # NETLIB (from netlib_official.json)
    N = json.load(open(os.path.join(ROOT, "benchmark", "experiments", "netlib_official.json"))) if "netlib" in which else []
    nrows = [(r["name"].replace("_", " "), r["K"]["kappa1"], r["Kh"]["kappa1"] if r["n_removed"] else None,
              r["K"]["kappa_final"], r["Kh"]["kappa_final"] if r["n_removed"] else None)
             for r in sorted(N, key=lambda r: r["name"]) if "KLEEMINTY" not in r["name"].upper()]
    for name, R, h in (("fig_kappa_mmhs", rows, 2.4), ("fig_kappa_netlib", nrows, 4.0)):
        if not R: continue
        names = [r[0] for r in R]
        with plt.rc_context(small):
            fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, h), sharey=True, sharex=True)
            _dumbbell(axes[0], names, [r[1] for r in R], [r[2] for r in R], "Al converger")
            _dumbbell(axes[1], names, [r[3] for r in R], [r[4] for r in R], "Tras 5 iteraciones adicionales")
            for ax in axes: ax.set_xlabel(r"$\kappa_1$", fontsize=9)
            handles = [plt.Line2D([], [], marker="o", ls="none", ms=4, color=BLUE, label=r"$K$"),
                       plt.Line2D([], [], marker="o", ls="none", ms=4, color=GREEN, label=r"$\widehat{K}$")]
            fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.05), fontsize=9, frameon=False)
            fig.tight_layout(w_pad=1.5)
            save_latex(fig, name)


def fig_eigenvalues_strip(probs=(("mm_HS21.mat", "HS21"), ("mm_DUAL2.mat", "DUAL2"), ("mm_QPCBLEND.mat", "QPCBLEND"))):
    """|eigenvalues| of K (blue) and K-hat (green) at convergence, one row per matrix."""
    small = dict(LATEX_RC, **{"xtick.labelsize": 8, "ytick.labelsize": 9, "axes.labelsize": 9,
                              "axes.linewidth": 0.6, "xtick.major.width": 0.6, "xtick.major.size": 2.5})
    rows = []
    for mat, name in probs:
        S = ik.ipm_with_K(mat); P = S["P"]; p = S["p"]
        x, l, mu, z, E = S["x"], S["lamda"], S["mu"], S["z"], S["removed"]
        rx, rl, _ = ik.residuals(P, x, l, mu, z)
        K, _ = ik.build_K(P, x, mu, z, S["tau"], rx, rl, np.arange(p))
        muh = mu.copy(); muh[E] = 0.0; keep = np.setdiff1d(np.arange(p), E)
        rx, rl, _ = ik.residuals(P, x, l, muh, z)
        Kh, _ = ik.build_K(P, x, muh, z, S["tau"], rx, rl, keep)
        rows.append((name, np.abs(np.linalg.eigvalsh(K)), np.abs(np.linalg.eigvalsh(Kh))))
    with plt.rc_context(small):
        fig, ax = plt.subplots(figsize=(TEXTWIDTH_IN, 2.6))
        yt, yl = [], []
        y = 0.0
        for name, wK, wH in rows:
            for w, lab, col in ((wK, r"$K$", BLUE), (wH, r"$\widehat{K}$", GREEN)):
                ax.hlines(y, w.min(), w.max(), color=col, lw=0.6, alpha=0.6)
                ax.plot(w, np.full_like(w, y), "|", ms=7, mew=0.7, color=col)
                yt.append(y); yl.append(f"{name}  {lab}")
                y -= 0.6
            y -= 0.5
        ax.set_xscale("log")
        ax.set_yticks(yt); ax.set_yticklabels(yl)
        ax.set_xlabel(r"$|\lambda|$")
        from matplotlib.lines import Line2D
        hd = [Line2D([], [], color=c, marker="o", ms=5, lw=0) for c in (BLUE, GREEN)]
        ax.legend(hd, [r"$K$", r"$\widehat{K}$"], loc="lower left", bbox_to_anchor=(0, 1.0),
                  ncol=2, frameon=False, fontsize=9, handletextpad=0.3, columnspacing=1.5, borderaxespad=0.2)
        ax.grid(axis="y", visible=False); ax.grid(axis="x", which="major", lw=0.4)
        ax.grid(which="minor", visible=False); ax.tick_params(which="minor", length=0)
        ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
        fig.tight_layout()
        save_latex(fig, "fig_eigenvalues_strip")


def fig_ratio_separation():
    """Clarabel's z*/mu* for all the restrictions of the HS/MM problems, sorted."""
    import json
    D = json.load(open(os.path.join(ROOT, "benchmark", "experiments", "ratio_ipm_vs_clarabel.json")))
    r = np.sort(np.clip([row["r_cl"] for d in D for row in d["rows"]], 1e-14, None))
    amb = int(((r >= 1e-2) & (r <= 1e2)).sum())
    small = dict(LATEX_RC, **{"xtick.labelsize": 8, "ytick.labelsize": 8, "axes.labelsize": 9,
                              "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                              "xtick.major.size": 2.5, "ytick.major.size": 2.5})
    with plt.rc_context(small):
        fig, ax = plt.subplots(figsize=(0.85 * TEXTWIDTH_IN, 2.8))
        ax.axhspan(1e-2, 1e2, color=GRID, alpha=0.7, lw=0)
        for v in (1e2, 1e-2):
            ax.axhline(v, color=INK2, lw=0.6, ls="--")
        ax.plot(np.arange(len(r)), r, "o", ms=1.6, color=BLUE, mew=0)
        ax.set_yscale("log"); ax.set_xlim(-10, len(r) + 10)
        ax.set_xlabel(r"Restricci$\acute{\mathrm{o}}$n (ordenadas por cociente)")
        ax.set_ylabel(r"$z_i^*/\mu_i^*$")
        ax.text(len(r) * 0.62, 1e2 * 2.5, r"$z_i^*/\mu_i^* = 100$", fontsize=8, color=INK2)
        ax.text(len(r) * 0.62, 1e-2 / 30, r"$z_i^*/\mu_i^* = \frac{1}{100}$", fontsize=8, color=INK2)
        ax.grid(which="minor", visible=False); ax.grid(axis="x", visible=False); ax.grid(axis="y", lw=0.4)
        ax.tick_params(which="minor", length=0)
        fig.tight_layout()
        save_latex(fig, "fig_ratio_separation")
    print("restricciones:", len(r), " en la zona ambigua:", amb)


def fig_ratio_netlib():
    """Same for NETLIB, removed restrictions in orange."""
    import json
    D = json.load(open(os.path.join(ROOT, "benchmark", "experiments", "netlib_cocientes.json")))
    r = np.concatenate([np.array(d["r_cl"]) for d in D]); rem = np.concatenate([np.array(d["removed"]) for d in D])
    r = np.clip(r, 1e-14, 1e14); o = np.argsort(r, kind="stable"); r, rem = r[o], rem[o]
    zone = (r >= 1e-2) & (r <= 1e2); hit = zone & rem
    small = dict(LATEX_RC, **{"xtick.labelsize": 8, "ytick.labelsize": 8, "axes.labelsize": 9,
                              "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                              "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.fontsize": 8})
    with plt.rc_context(small):
        fig, ax = plt.subplots(figsize=(0.85 * TEXTWIDTH_IN, 2.8))
        ax.axhspan(1e-2, 1e2, color=GRID, alpha=0.7, lw=0)
        for v in (1e2, 1e-2):
            ax.axhline(v, color=INK2, lw=0.6, ls="--")
        x = np.arange(len(r))
        ax.plot(x[~rem], r[~rem], "o", ms=1.4, color=BLUE, mew=0)     # not removed
        ax.plot(x[rem], r[rem], "o", ms=1.4, color=ORANGE, mew=0)     # removed
        ax.set_yscale("log"); ax.set_xlim(-50, len(r) + 50)
        ax.set_xlabel(r"Restricci$\acute{\mathrm{o}}$n (ordenadas por cociente)")
        ax.set_ylabel(r"$z_i^*/\mu_i^*$")
        ax.grid(which="minor", visible=False); ax.grid(axis="x", visible=False); ax.grid(axis="y", lw=0.4)
        ax.tick_params(which="minor", length=0)
        fig.tight_layout()
        save_latex(fig, "fig_ratio_netlib")
    print("restricciones:", len(r), " zona ambigua:", int(zone.sum()), " eliminadas ahi:", int(hit.sum()),
          " max <100 fuera de 1/100:", r[(r < 100) & (r > 1e-2)].max() if zone.any() else None)


if __name__ == "__main__":
    fig_mu_z_tres_casos()
    fig_kappa_dumbbell()
    fig_eigenvalues_strip()
    fig_ratio_separation()
    fig_ratio_netlib()
