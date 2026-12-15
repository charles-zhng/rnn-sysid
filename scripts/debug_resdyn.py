import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
import sys
sys.path.insert(0, "experiments")
import exp3_pointmass as e3
from rnn_sysid.estimators import resdyn
from rnn_sysid import evaluate as ev
loop = e3.make_loop()
for tau in (0.0, 0.2):
    dirs, p, out = e3.gen(loop, 400, tau, "vel", jax.random.PRNGKey(1))
    h = np.asarray(out["h"])
    for fixed in ({"r": 4, "d": 4, "l": 2, "alpha": 1e2}, {"r": 4, "d": 4, "l": 2, "alpha": 1e5}, {"r": 1, "d": 4, "l": 2, "alpha": 1e5}):
        r = resdyn.fit(h, dirs, np.ones(400, bool), fixed=fixed)
        A = r["A"][e3.T0:].mean(0)
        print(tau, fixed, "rho %.4f" % np.abs(np.linalg.eigvals(A)).max(), "A_err %.3f" % ev.rel_fro(A, loop.A),
              "eig(A_true+BC) rho %.4f" % np.abs(np.linalg.eigvals(loop.A + loop.B)).max())
    rr = resdyn.fit(h, dirs, np.ones(400, bool), dims=[1, 2, 3, 4])
    print("CV choice", {k: rr[k] for k in ("r", "d", "l", "alpha")})
