"""Hold-phase identification diagnostics: is OLS failing from nonlinearity or from unexcited directions?"""
import jax
import jax.numpy as jnp
import numpy as np
import sys
sys.path.insert(0, "experiments")
import exp2_arm as e2
from rnn_sysid import arm, armexp, evaluate as ev
size, seed = int(sys.argv[1]), int(sys.argv[2])
sys_ = armexp.ArmSystem.load(size, "base", seed)
n = sys_.n
nom = jax.jit(arm.make_rollout(sys_.ctrl, sys_.env, 400))(jax.random.PRNGKey(0), sys_.spec(400))
y_eq, r, J = armexp.solve_equilibrium(sys_, np.concatenate([np.asarray(nom["h"][-1]), np.asarray(nom["x"][-1])]))
ops = armexp.local_operators(sys_, y_eq)
A0, B0 = ops["A"], ops["B"]
print("A* rho", np.abs(np.linalg.eigvals(A0)).max(), "|B*|", np.linalg.norm(B0))
for amp in (0.1, 0.5):
    N = 600
    key = jax.random.PRNGKey(3)
    p = amp * jnp.asarray(arm.PROBE_SCALE) * jax.random.normal(key, (N, e2.T_ID, 6))
    o = armexp.run_batches(sys_, e2.T_ID, e2.hold_specs(sys_, y_eq, N, p=p), jax.random.split(key, N))
    dh = np.asarray(o["h"]) - y_eq[:n]; ds = np.asarray(o["s"]) - ops["obs_eq"][:6]
    Y = dh[:, e2.T0 + 1:].reshape(-1, n); X = np.concatenate([dh[:, e2.T0:-1], ds[:, e2.T0:]], -1).reshape(-1, n + 6)
    th = np.linalg.lstsq(X, Y, rcond=None)[0].T
    res_ols = np.mean((Y - X @ th.T) ** 2); res_true = np.mean((Y - X @ np.hstack([A0, B0]).T) ** 2)
    sv = np.linalg.svd(X - X.mean(0), compute_uv=False); sv = sv / sv[0]
    C = np.cov(dh[:, e2.T0:].reshape(-1, n).T); w, V = np.linalg.eigh(C); w, V = w[::-1], V[:, ::-1]
    k = int(np.searchsorted(np.cumsum(w) / w.sum(), 0.999)) + 1
    Vk = V[:, :k]
    A, B = th[:, :n], th[:, n:]
    sub = np.linalg.norm((A - A0) @ Vk) / np.linalg.norm(A0 @ Vk)
    def irf(A, B, L=30):
        out = []; M = B.copy()
        for _ in range(L): out.append(M); M = A @ M
        return np.stack(out)
    irf_err = np.linalg.norm(irf(A, B) - irf(A0, B0)) / np.linalg.norm(irf(A0, B0))
    print(f"amp {amp}: var(dh) {np.var(dh[:, e2.T0:]):.2e}  resid OLS {res_ols:.2e} true-linear {res_true:.2e} | "
          f"regressor sv min/max {sv[-1]:.1e}, #sv>1e-3 {int((sv>1e-3).sum())}/{n+6} | 99.9% var dims {k} | "
          f"A_err full {ev.rel_fro(A, A0):.3f} subspace {sub:.3f} | B_err {ev.rel_fro(B, B0):.3f} | IRF err {irf_err:.3f}")
