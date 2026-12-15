"""Open-loop twins of trained arm controllers (exp 22).

A twin is a GRU that never senses the arm. Its only input is the task context: the target position relative to the
start position and the go cue. It is trained by supervised learning to reproduce one closed-loop network's
noise-free muscle commands to each of the 8 targets, with neural noise and slow upstream input injected during
training so that its own trajectory is stable. Its mean reach therefore matches the original's, while it cannot
correct deviations of the arm.

In the arm rollout the twin runs with replay (fb_gain 0) of `blind_obs`, the original's nominal observation with the
sensory channels frozen and target-minus-finger replaced by target-minus-start; the twin reads only the context.
Order matches the GRU wrapper: h[t+1] = F(h[t], obs[t]), u[t] = H(h[t+1]).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

TF, GO = slice(4, 6), 7          # obs = [qpos(2), qvel(2), target-finger(3), go_cue(1)]
TF_SCALE = 0.1                   # m; target distance is about 0.1 m


def features(obs):
    return jnp.concatenate([obs[..., TF] / TF_SCALE, obs[..., GO:GO + 1]], -1)


def features_closed(obs, mu, sd):
    """Closed-loop twin input: standardized joint angles and velocities, target-minus-finger, go cue."""
    return jnp.concatenate([(obs[..., 0:4] - mu) / sd, obs[..., TF] / TF_SCALE, obs[..., GO:GO + 1]], -1)


def init_params(key, n, d_in=3, d_out=6):
    ks = jax.random.split(key, 4)
    s_in, s_h = 1.0 / np.sqrt(d_in), 1.0 / np.sqrt(n)
    return {"Wx": s_in * jax.random.normal(ks[0], (d_in, 3 * n)), "Uh": s_h * jax.random.normal(ks[1], (n, 3 * n)),
            "b": jnp.zeros(3 * n), "Wo": s_h * jax.random.normal(ks[2], (n, d_out)), "bo": jnp.full(d_out, -2.0)}


def gru_step(p, h, x):
    n = h.shape[-1]
    gx, gh = x @ p["Wx"] + p["b"], h @ p["Uh"]
    z = jax.nn.sigmoid(gx[..., :n] + gh[..., :n])
    r = jax.nn.sigmoid(gx[..., n:2 * n] + gh[..., n:2 * n])
    c = jnp.tanh(gx[..., 2 * n:] + r * gh[..., 2 * n:])
    return (1 - z) * c + z * h


def readout(p, h):
    return jax.nn.sigmoid(h @ p["Wo"] + p["bo"])


@dataclass
class OpenLoopController:
    params: Any
    env: Any
    delay: int = 0

    @property
    def n(self) -> int:
        return int(self.params["Uh"].shape[0])

    def F(self, h, obs):
        if "mu" in self.params:      # closed-loop twin (behavior cloning with sensory input)
            return gru_step(self.params, h, features_closed(obs, self.params["mu"], self.params["sd"]))
        return gru_step(self.params, h, features(obs))

    def H(self, h):
        return readout(self.params, h)

    @classmethod
    def load(cls, path: Path, env):
        d = np.load(path)
        return cls(params={k: jnp.asarray(d[k]) for k in ("Wx", "Uh", "b", "Wo", "bo", "mu", "sd") if k in d}, env=env)


def blind_obs(obs, finger):
    """Nominal obs [8, T, obs] with sensory channels frozen at t = 0 and target-finger replaced by target-start."""
    b = np.array(obs, np.float64)
    b[:, :, 0:4] = b[:, :1, 0:4]
    f = np.asarray(finger)[:, :b.shape[1], :2]     # finger at the time of each observation
    b[:, :, TF] = b[:, :, TF] + f - f[:, :1]
    return b


def train(X, U, n=64, steps=3000, batch_rep=8, eps=0.005, sigma_q=0.02, tau_q=0.2, act_cost=1e-3, lr=3e-3, seed=0, log=print):
    """X [R, T, d] input features, U [R, T, 6] target commands. With R = 8 (one row per target) every batch holds
    batch_rep copies of each row; with more rows (behavior cloning from noisy rollouts) batches of 64 rows are drawn.
    Returns params and the final RMS command error."""
    import optax
    T = X.shape[1]
    X, U = jnp.asarray(X, jnp.float32), jnp.asarray(U, jnp.float32)
    params = init_params(jax.random.PRNGKey(seed), n, d_in=X.shape[-1])
    R = X.shape[0]
    opt = optax.adam(optax.cosine_decay_schedule(lr, steps, 0.02))
    state = opt.init(params)
    a = float(np.exp(-0.01 / tau_q))

    def loss_fn(p, key):
        ke, kq, kd = jax.random.split(key, 3)
        if R == 8:
            B = R * batch_rep
            x = jnp.tile(X, (batch_rep, 1, 1)); u = jnp.tile(U, (batch_rep, 1, 1))
        else:
            B = 64
            idx = jax.random.randint(jax.random.fold_in(key, 7), (B,), 0, R)
            x, u = X[idx], U[idx]
        e = eps * jax.random.normal(ke, (T, B, n))
        w = sigma_q * np.sqrt(1 - a * a) * jax.random.normal(kq, (T, B))
        d = jax.random.normal(kd, (B, n)); d = d / jnp.linalg.norm(d, axis=-1, keepdims=True)

        def step(c, xs):
            h, q = c
            xt, et, wt = xs
            q = a * q + wt
            h = gru_step(p, h, xt) + et + q[:, None] * d
            return (h, q), (readout(p, h), h)
        (_, _), (uh, hs) = jax.lax.scan(step, (jnp.zeros((B, n)), sigma_q * jax.random.normal(kd, (B,))),
                                         (jnp.swapaxes(x, 0, 1), e, w))
        err = jnp.mean((jnp.swapaxes(uh, 0, 1) - u) ** 2)
        return err + act_cost * jnp.mean(hs ** 2), err

    @jax.jit
    def update(p, s, key):
        (l, err), g = jax.value_and_grad(loss_fn, has_aux=True)(p, key)
        upd, s = opt.update(g, s, p)
        return optax.apply_updates(p, upd), s, err

    key = jax.random.PRNGKey(seed + 1)
    for i in range(steps):
        key, k = jax.random.split(key)
        params, state, err = update(params, state, k)
        if i % 500 == 0 or i == steps - 1:
            log(f"step {i}: command RMS error {float(jnp.sqrt(err)):.4f} (target command RMS {float(jnp.sqrt(jnp.mean(U ** 2))):.3f})")
    return {k: np.asarray(v) for k, v in params.items()}, float(jnp.sqrt(err))
