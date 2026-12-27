"""Clarabel reference solution (oracle) and the HS/MM problem list used by the experiments."""
import numpy as np
import scipy.sparse as sp
from qpsolvers import Problem, solve_problem

# problem set: (mat_file, label)
CORE = [("mm_TAME.mat","TAME"), ("mm_HS21.mat","HS21"), ("mm_HS35.mat","HS35"),
        ("mm_HS53.mat","HS53"), ("mm_DUAL4.mat","DUAL4"), ("mm_DUAL1.mat","DUAL1"),
        ("mm_DUAL2.mat","DUAL2"), ("mm_DUAL3.mat","DUAL3"), ("mm_QPCBLEND.mat","QPCBLEND")]


def oracle(R):
    """Clarabel solution x*, mu*, and distance to the OSQP solution."""
    Q, c, A, b, F, d = R["Q"], R["c"], R["A"], R["b"], R["F"], R["d"]
    kw = dict(P=sp.csc_matrix(Q), q=c, G=sp.csc_matrix(-F), h=-d)
    if A.shape[0] > 0:
        kw.update(A=sp.csc_matrix(A), b=b)
    sol = solve_problem(Problem(**kw), solver="clarabel")
    x_cl, mu_cl = sol.x, np.maximum(np.asarray(sol.z).ravel(), 0.0)
    # OSQP as a second check
    import qpsolvers
    try:
        x_os = qpsolvers.solve_qp(P=kw["P"], q=kw["q"], G=kw["G"], h=kw["h"],
                                  A=kw.get("A"), b=kw.get("b"), solver="osqp")
        agree = np.linalg.norm(x_cl - x_os, np.inf) if x_os is not None else np.nan
    except Exception:
        agree = np.nan
    return x_cl, mu_cl, agree


