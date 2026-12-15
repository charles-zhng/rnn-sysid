"""Similarity penalty of Qian and Pehlevan 2025 (arXiv 2509.21504, Eq. 3-4, Sec. 2.2), adapted to the GRU arm
controller (exp_40).

    penalty = mean_j S(X, Y_j),   S(X, Y) = |X (X'X + rho I)^-1 X' Y|^2 / |Y|^2,   rho = 1e-3

X = the new network's hidden states, Y_j = reference network j's hidden states, both flattened over trials and steps
([trials * steps, 64]) and each projected on the null space of its own command readout (the first 6 columns of the
policy's `mean_layer` kernel: u = sigmoid(h @ K[:, :6] + b)). No centering. Direction as in the paper: the new
network's activity is the regressor, the reference activity the target. The paper sums over the references; here it is
the mean, so lambda_paper = lambda / n_refs.

Closed loop: the reference activity Y_j is recomputed on the new network's own trajectories, i.e. reference network j
is driven by the observations the new network's closed loop produced (same reaches, same sensory stream, as the
paper's same inputs). Y_j is held fixed for the gradient (stop_gradient), as the paper's frozen references.
"""
from __future__ import annotations

import jax
import jax.numpy as jp

RHO = 1e-3
N_CMD = 6


def readout(policy):
    """[hidden, 6] command readout of a policy parameter tree."""
    return policy["params"]["mean_layer"]["kernel"][:, :N_CMD]


def null_proj(h, K):
    """Project rows of h [..., n] on the null space of the readout K [n, 6] (h -> h (I - Q Q'), Q = basis of col(K))."""
    Q, _ = jp.linalg.qr(K)
    return h - (h @ Q) @ Q.T


def similarity_many(X, Ys, rho=RHO):
    """S(X, Y_j) for each j. X [m, n]; Ys [R, m, n] -> [R]."""
    n = X.shape[1]
    G = X.T @ X + rho * jp.eye(n, dtype=X.dtype)
    XtY = jp.einsum("mi,rmj->rij", X, Ys)                       # [R, n, n]
    B = jax.vmap(lambda c: jp.linalg.solve(G, c))(XtY)          # [R, n, n]
    pred = jp.einsum("mi,rij->rmj", X, B)
    return jp.sum(pred ** 2, (1, 2)) / jp.sum(Ys ** 2, (1, 2))


def reference_hidden(networks, ref_norm, ref_policy, obs_state):
    """Hidden states [trials, T, n] of one reference network driven by the observations obs_state [trials, T, d]
    (h[t+1] = F_ref(h[t], obs[t]), h[0] = 0; aligned with the trainer's out["h"])."""
    n = int(networks.rnn_hidden_size)

    def trial(o):
        def step(h, ot):
            _, h2 = networks.policy_network.apply(ref_norm, ref_policy, {"state": ot}, h)
            return h2, h2
        return jax.lax.scan(step, jp.zeros(n), o)[1]
    return jax.vmap(trial)(obs_state)


def penalty(h, policy, ref_h, ref_K):
    """Mean over references of S(null-projected h, null-projected ref_h). h [B, T, n] (new network, differentiable);
    ref_h [R, B, T, n]; ref_K [R, n, 6]. Returns (mean S, S per reference)."""
    n = h.shape[-1]
    X = null_proj(h.reshape(-1, n), readout(policy))
    Ys = jax.vmap(lambda y, k: null_proj(y.reshape(-1, n), k))(jax.lax.stop_gradient(ref_h), ref_K)
    S = similarity_many(X, jax.lax.stop_gradient(Ys))
    return jp.mean(S), S
