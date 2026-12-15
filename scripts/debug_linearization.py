import jax
import jax.numpy as jnp
import numpy as np
from rnn_sysid import arm, armexp
sys_ = armexp.ArmSystem.load(256, "base", 20)
n = sys_.n
T_nom = 400
nom = jax.jit(arm.make_rollout(sys_.ctrl, sys_.env, T_nom))(jax.random.PRNGKey(0), sys_.spec(T_nom))
y0 = np.concatenate([np.asarray(nom["h"][-1]), np.asarray(nom["x"][-1])])
y_eq, r, J = armexp.solve_equilibrium(sys_, y0)
ops = armexp.local_operators(sys_, y_eq)
A, B, R, Px, Pu, Pf, S = (ops[k] for k in ("A", "B", "R", "Px", "Pu", "Pf", "S"))
# assembled loop Jacobian (readout lag 1)
top = np.hstack([A, B @ S]); bot = np.hstack([Pu @ R @ A, Px + Pu @ R @ B @ S])
J_asm = np.vstack([top, bot])
print("J vs assembled max diff", np.abs(J - J_asm).max(), "|J|", np.abs(J).max())
M, *_ = armexp.closed_loop_map(sys_)
Mj = jax.jit(M)
# nonlinear iterate vs linear from a small perturbation in h
d = np.zeros_like(y_eq); d[:n] = 1e-3 * np.random.default_rng(0).normal(size=n)
y = jnp.asarray(y_eq + d); lin = d.copy()
for k in range(20):
    y = Mj(y); lin = J @ lin
    if k in (0, 4, 19):
        print("step", k, "nonlin dev", np.linalg.norm(np.asarray(y) - y_eq), "lin", np.linalg.norm(lin), "diff", np.linalg.norm(np.asarray(y) - y_eq - lin))
# rollout from equilibrium vs M iteration (no perturbation): does the rollout stay at y_eq?
T = 30
spec = sys_.spec(T, h0=jnp.asarray(y_eq[:n]), x0=jnp.asarray(y_eq[n:]), use_x0=jnp.array(True), t0=jnp.array(armexp.HOLD_T0, jnp.int32))
o = jax.jit(arm.make_rollout(sys_.ctrl, sys_.env, T))(jax.random.PRNGKey(0), spec)
print("rollout drift h", np.abs(np.asarray(o["h"]) - y_eq[:n]).max(), "x", np.abs(np.asarray(o["x"]) - y_eq[n:]).max())
print("first-step h diff vs M", np.abs(np.asarray(o["h"][1]) - np.asarray(Mj(jnp.asarray(y_eq)))[:n]).max())
print("obs rollout vs obs_eq", np.abs(np.asarray(o["obs"][0]) - ops["obs_eq"]).max())
