"""Hybrid closed loop: an identified LINEAR controller model driving the NONLINEAR MuJoCo arm.

This is how a fitted controller would be used to predict a new experiment: plug it into a
biomechanical simulator of the (possibly altered) body. It avoids linearizing the body, whose
muscle activation dynamics switch time constant at the hold equilibrium (ctrl == act), which puts a
floor of 14-83% on purely linear predictions (Exp 2).

Controller model (deviation coordinates, padded to fixed sizes so one compiled rollout serves every
method): z[t+1] = A z[t] + B (s[t] - s_ref); y[t+1] = C z[t+1];
u[t] = clip(u_ref + sum_j R[j] y[t+1-j], 0, 1).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from rnn_sysid import arm, armexp


def pad_params(A, B, C, R, s_ref, u_ref, Zmax, Ymax, rmax):
    nz, ny, r = A.shape[0], C.shape[0], R.shape[0]
    assert nz <= Zmax and ny <= Ymax and r <= rmax, (nz, ny, r)
    Ap = np.zeros((Zmax, Zmax)); Ap[:nz, :nz] = A
    Bp = np.zeros((Zmax, B.shape[1])); Bp[:nz] = B
    Cp = np.zeros((Ymax, Zmax)); Cp[:ny, :nz] = C
    Rp = np.zeros((rmax, R.shape[1], Ymax)); Rp[:r, :, :ny] = R
    f32 = lambda a: jnp.asarray(a, jnp.float32)
    return {"A": f32(Ap), "B": f32(Bp), "C": f32(Cp), "R": f32(Rp), "s_ref": f32(s_ref), "u_ref": f32(u_ref)}


def make_hybrid_rollout(env, T, Zmax, Ymax, rmax, x0, t0=armexp.HOLD_T0, angle_index=0):
    """rollout(params, force [T, 2], cursor [T, 2]) -> dict(y [T+1, Ymax], finger [T+1, 2], u [T, nu]).
    Starts at the arm state x0 with the controller model at rest (z = 0)."""
    body_id = int(env._mj_model.geom_bodyid[env._finger_geom_id])
    axes = list(env._target_axes)[:2]
    nq, nv = int(env._mj_model.nq), int(env._mj_model.nv)
    x0 = jnp.asarray(x0)

    def rollout(params, force, cursor):
        state = env.reset(jax.random.PRNGKey(0))
        info = dict(state.info)
        ang = env._task.angles_rad[angle_index]
        tgt = info["start_xy"] + env._task.center_out_distance * jnp.stack(
            [jnp.cos(ang), jnp.sin(ang)] + [jnp.zeros(())] * (len(env._target_axes) - 2))
        info.update(angle_index=jnp.array(angle_index), final_target_xy=tgt, tg_step=jnp.array(arm.TG_STEP, jnp.int32),
                    go_step=jnp.array(arm.GO_STEP, jnp.int32), step_count=jnp.array(t0, jnp.int32))
        data = arm.set_arm_state(state.data, x0, nq, nv)
        data = env._set_target_position(data, env._task.displayed_target_xy(env, info))
        state = state.replace(data=data, info=info, obs=env._task.get_obs(env, data, info))
        z0 = jnp.zeros(params["A"].shape[0])
        yw0 = jnp.zeros((params["R"].shape[0], params["C"].shape[0]))

        def step(carry, xs):
            st, z, yw = carry
            f_t, c_t = xs
            s = st.obs["state"][arm.SENS].at[arm.TF].add(-c_t)
            z2 = params["A"] @ z + params["B"] @ (s - params["s_ref"])
            y2 = params["C"] @ z2
            yw2 = jnp.concatenate([y2[None], yw[:-1]], 0)
            u = jnp.clip(params["u_ref"] + jnp.einsum("juy,jy->u", params["R"], yw2), 0.0, 1.0)
            frc = jnp.zeros(3).at[axes[0]].set(f_t[0]).at[axes[1]].set(f_t[1])
            d = st.data.replace(xfrc_applied=st.data.xfrc_applied.at[body_id, :3].set(frc))
            st2 = env.step(st.replace(data=d), u)
            return (st2, z2, yw2), {"y": y2, "u": u, "finger": env._finger_xy(st.data)[:2]}

        (stT, _, _), out = jax.lax.scan(step, (state, z0, yw0), (force, cursor))
        out["y"] = jnp.concatenate([jnp.zeros((1, Ymax)), out["y"]], 0)
        out["finger"] = jnp.concatenate([out["finger"], env._finger_xy(stT.data)[:2][None]], 0)
        return out

    return jax.jit(jax.vmap(rollout, in_axes=(None, 0, 0)))


def gru_response(system, y_eq, T, force, cursor):
    """True nonlinear GRU closed-loop responses (perturbed minus unperturbed, noise and drive free)."""
    n = system.n
    N = force.shape[0]
    kw = dict(h0=jnp.broadcast_to(jnp.asarray(y_eq[:n]), (N, n)), x0=jnp.broadcast_to(jnp.asarray(y_eq[n:]), (N, len(y_eq) - n)),
              use_x0=jnp.ones(N, bool), t0=jnp.full(N, armexp.HOLD_T0, jnp.int32))
    keys = jax.random.split(jax.random.PRNGKey(0), N)
    base = armexp.run_batches(system, T, armexp.broadcast_spec(system, T, N, **kw), keys)
    pert = armexp.run_batches(system, T, armexp.broadcast_spec(system, T, N, force=jnp.asarray(force, jnp.float32),
                                                             cursor=jnp.asarray(cursor, jnp.float32), **kw), keys)
    return {"h": pert["h"] - base["h"], "hand": pert["finger"] - base["finger"], "u": pert["u"] - base["u"],
            "base_finger": base["finger"]}


def test_perturbations(T, n_dir=8, force_N=1.0, cursor_m=0.01, on=20, f_len=5, c_len=30):
    """Held-out tests: 50 ms force pulses and 300 ms cursor displacements in n_dir directions."""
    ang = 2 * np.pi * np.arange(n_dir) / n_dir
    d = np.stack([np.cos(ang), np.sin(ang)], 1)
    F = np.zeros((2 * n_dir, T, 2)); Cc = np.zeros((2 * n_dir, T, 2))
    F[:n_dir, on:on + f_len] = force_N * d[:, None]
    Cc[n_dir:, on:on + c_len] = cursor_m * d[:, None]
    return F, Cc, n_dir
