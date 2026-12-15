"""exp_52: the regularizers of Sussillo, Churchland, Kaufman & Shenoy (2015, Nat Neurosci 18:1025, Online Methods,
"Training the network") for the GRU arm controller, shared by the supervised trainer (train_supervised.py) and brax
recurrent PPO (train_variants.py, injected without editing brax).

Sussillo et al.: tau dx/dt = -x + J r + B u + b, r = tanh(x), z = W r + b_z; E_R = E + alpha R_L2 + beta R_FR + gamma R_J,
  R_L2 = sum B_ij^2 + sum W_ij^2                     (input and output weights; not J, not biases)
  R_FR = 1/(C N T) sum_c sum_i int r_i(c, t)^2 dt     (mean squared rate)
  R_J  = 1/(C T) sum_c int || d(J r(c, t)) / dx(c, t) ||_F^2 dt   (= ||J diag(r'(x))||_F^2; the leak -x is excluded,
                                                       so the penalty pushes every mode toward pure decay at rate 1/tau)
  and for R_J they used only the direct dependence on J in the gradient (not the dependence through earlier states).

Analogs here (GRU h[t+1] = F(h[t], s[t]), mean head u = sigmoid(h[t+1] K + b)):
  R_L2 = sum of squares of the GRU input kernels (observation -> hidden: ir, iz, in) and of the readout kernel
         columns of the command mean (mean_layer kernel[:, :n_act]); no biases, no recurrent kernels, no critic
  R_FR = mean(h^2): the existing activity cost (activity_cost * mean(h^2)) of both learners, scaled
  R_J  = mean over trials and steps of ||dF/dh (h[t], s[t])||_F^2, evaluated at stop_gradient(h[t], s[t]): the
         gradient is the direct dependence on the parameters at the visited states (as Sussillo's simplified
         derivative), and is the same kind of gradient for both learners (no path through the arm or earlier steps).
         Why ||dF/dh||^2 and not ||dF/dh - I||^2: Euler-discretized, Sussillo's net has dF/dx = (1 - dt/tau) I +
         (dt/tau) J diag(r'), so his term is the Jacobian minus its fixed leak part, and it drives every mode to
         the fastest decay the model has. The GRU has no fixed leak (its leak diag(z) is learned), and its fastest
         decay is within one step (dF/dh = 0); ||dF/dh||^2 drives toward that and penalizes slow modes (an eigenvalue
         near 1 costs about 1). ||dF/dh - I||^2 = dt^2 ||A||^2 for the continuous-time Jacobian A includes the leak and
         favours integrators (dF/dh = I), the opposite of Sussillo's aim.
         Estimated by Hutchinson: ||M||_F^2 = E_v ||M v||^2 with Rademacher v (K probes per state, jvp), unbiased in
         value and gradient.
"""
from __future__ import annotations

import jax
import jax.numpy as jp

INPUT_KERNELS = ("ir", "iz", "in")     # flax GRUCell input (observation -> hidden) Dense layers
N_ACT = 6


def _names(path):
    return [getattr(k, "key", getattr(k, "name", str(k))) for k in path]


def input_readout_l2(policy, n_act: int = N_ACT):
    """R_L2 of a policy parameter tree: sum of squares of the GRU input kernels and the command-mean readout kernel."""
    tot, found = 0.0, set()
    for path, leaf in jax.tree_util.tree_flatten_with_path(policy)[0]:
        names = _names(path)
        if names[-1] != "kernel":
            continue
        if "rnn_cell" in names and names[-2] in INPUT_KERNELS:
            tot = tot + jp.sum(jp.square(leaf))
            found.add(names[-2])
        elif names[-2] == "mean_layer":
            tot = tot + jp.sum(jp.square(leaf[:, :n_act]))
            found.add("mean_layer")
        elif "output_mlp" in names:
            raise ValueError("policy has hidden output layers; R_L2's readout is ambiguous")
    assert found == set(INPUT_KERNELS) | {"mean_layer"}, found
    return tot


def rademacher(key, shape):
    return jax.random.rademacher(key, shape, jp.float32)


def jacobian_sq(step_h, h, probes):
    """Hutchinson estimate of mean_m ||dF/dh (h_m)||_F^2. step_h: [M, n] -> [M, n] (rows independent, e.g. the policy
    apply with the observation fixed); h [M, n]; probes [K, M, n]. Returns a scalar (mean over rows of mean over K of
    ||J v||^2)."""
    jv = jax.vmap(lambda v: jax.jvp(step_h, (h,), (v,))[1])(probes)          # [K, M, n]
    return jp.mean(jp.sum(jp.square(jv), -1))


def jacobian_sq_exact(step_h, h):
    """mean_m ||dF/dh (h_m)||_F^2 from the full Jacobians (tests): one batched jvp per basis vector e_i gives column i
    of every row's Jacobian."""
    n = h.shape[-1]
    basis = jp.broadcast_to(jp.eye(n, dtype=h.dtype)[:, None, :], (n,) + h.shape)   # [n, M, n]
    cols = jax.vmap(lambda v: jax.jvp(step_h, (h,), (v,))[1])(basis)                 # [n(i), M, n(out)]
    return jp.mean(jp.sum(jp.square(cols), (0, 2)))


def policy_jacobian_sq(apply, normalizer, policy, obs, h, key, k_probes: int):
    """R_J at states (h [M, n], obs [M, ...] pytree) for one policy: dF/dh with the states held fixed (stop_gradient);
    apply(normalizer, policy, obs, h) -> (logits, h_new)."""
    h, obs = jax.lax.stop_gradient((h, obs))
    probes = rademacher(key, (k_probes,) + h.shape)
    return jacobian_sq(lambda hh: apply(normalizer, policy, obs, hh)[1], h, probes)


# ------------------------------------------------------------------------------------------- brax recurrent PPO
def ppo_regularizers(params, normalizer_params, data, rng, rnn_ppo_network, k_probes: int):
    """(R_L2, R_J, mean(h^2)) of the policy on one PPO minibatch. The hidden states are recomputed exactly as brax's
    loss does (current policy, initial hidden of each sequence, reset to 0 after done) with gradients stopped; R_J is
    taken at every (h[t], obs[t]) of the minibatch. data: brax Transition [B, T, ...]."""
    apply = rnn_ppo_network.policy_network.apply
    obs = jax.tree_util.tree_map(lambda x: jp.swapaxes(x, 0, 1), data.observation)          # [T, B, ...]
    done = jp.swapaxes(data.discount, 0, 1) < 0.5
    h0 = data.extras["policy_extras"]["initial_policy_hidden"]
    h0 = h0[:, 0] if h0.ndim > 2 else h0

    def step(h, inp):
        o, d = inp
        _, h_new = apply(normalizer_params, params.policy, o, h)
        return jp.where(d[..., None], 0.0, h_new), (h, h_new)

    _, (h_in, h_out) = jax.lax.scan(step, jax.lax.stop_gradient(h0), (obs, done))
    h_in, h_out = jax.lax.stop_gradient((h_in, h_out))
    T, B, n = h_in.shape
    flat = lambda x: x.reshape((T * B,) + x.shape[2:])
    r_j = policy_jacobian_sq(apply, normalizer_params, params.policy, jax.tree_util.tree_map(flat, obs), flat(h_in),
                             jax.random.fold_in(rng, 52_052), k_probes)
    return input_readout_l2(params.policy), r_j, jp.mean(jp.square(h_out))


def wrap_loss(orig, weight_l2_cost: float, jacobian_cost: float, k_probes: int, measure: bool = False):
    """brax compute_rnn_ppo_loss + weight_l2_cost * R_L2 + jacobian_cost * R_J (policy parameters only). Metrics:
    sus_weight_l2 / sus_jacobian (raw values), sus_weight_l2_loss / sus_jacobian_loss (weighted), sus_h2_recomputed
    (mean h^2 of the recomputed states; equals brax's activity_loss / activity_cost). measure=True also logs the
    gradient norms (policy parameters) of policy_loss, activity_loss, R_L2 and R_J, and mean |policy_loss|."""
    def loss(params, normalizer_params, data, rng, *args, **kw):
        net = kw["rnn_ppo_network"]
        total, metrics = orig(params, normalizer_params, data, rng, *args, **kw)
        r_l2, r_j, h2 = ppo_regularizers(params, normalizer_params, data, rng, net, k_probes)
        extra = weight_l2_cost * r_l2 + jacobian_cost * r_j
        metrics = {**metrics, "sus_weight_l2": r_l2, "sus_jacobian": r_j, "sus_h2_recomputed": h2,
                   "sus_weight_l2_loss": weight_l2_cost * r_l2, "sus_jacobian_loss": jacobian_cost * r_j,
                   "abs_policy_loss": jp.abs(metrics["policy_loss"])}
        if measure:
            def term(name):
                def f(pol):
                    p = params.replace(policy=pol)
                    if name in ("policy_loss", "activity_loss"):
                        return orig(p, normalizer_params, data, rng, *args, **kw)[1][name]
                    l2, j, _ = ppo_regularizers(p, normalizer_params, data, rng, net, k_probes)
                    return l2 if name == "weight_l2" else j
                return f
            for name in ("policy_loss", "activity_loss", "weight_l2", "jacobian"):
                g = jax.grad(term(name))(jax.lax.stop_gradient(params.policy))
                metrics[f"gnorm_{name}"] = jax.lax.stop_gradient(
                    jp.sqrt(sum(jp.sum(jp.square(x)) for x in jax.tree_util.tree_leaves(g))))
        return total + extra, {**metrics, "total_loss": total + extra}

    loss.__sussillo__ = orig
    return loss


def install(weight_l2_cost: float, jacobian_cost: float, k_probes: int = 4, measure: bool = False):
    """Replace brax's recurrent PPO loss by wrap_loss(...) (call before brax builds its training step)."""
    import brax.training.agents.recurrent_ppo.losses as L
    if not hasattr(L.compute_rnn_ppo_loss, "__sussillo__"):
        L.compute_rnn_ppo_loss = wrap_loss(L.compute_rnn_ppo_loss, weight_l2_cost, jacobian_cost, k_probes, measure)


PRINT_KEYS = ("policy_loss", "abs_policy_loss", "activity_loss", "sus_weight_l2", "sus_jacobian", "sus_h2_recomputed",
              "sus_weight_l2_loss", "sus_jacobian_loss", "gnorm_policy_loss", "gnorm_activity_loss", "gnorm_weight_l2",
              "gnorm_jacobian", "kl_mean")


def install_print():
    """Print the keys above at every brax log point (`sus step <env steps> key=value ...` lines in the job log);
    training is unchanged (as ppo_diag.install_print)."""
    import brax.training.agents.recurrent_ppo.train as T
    if hasattr(T.train, "__sussillo_print__"):
        return
    orig = T.train

    def train(*args, progress_fn=None, **kw):
        def pf(step, metrics):
            got = [k for k in PRINT_KEYS if f"training/{k}" in metrics]
            if got:
                print(f"sus step {int(step)} " + " ".join(
                    f"{k}={float(metrics['training/' + k]):.6g}" for k in got), flush=True)
            return progress_fn(step, metrics)
        return orig(*args, progress_fn=pf if progress_fn is not None else None, **kw)

    train.__sussillo_print__ = orig
    T.train = train
