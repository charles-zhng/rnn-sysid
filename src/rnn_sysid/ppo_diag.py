"""exp_42: how far the policy moves per batch in brax recurrent PPO, logged without editing brax.

`install()` replaces `brax.training.agents.recurrent_ppo.losses.compute_rnn_ppo_loss` with a wrapper that calls the
original loss unchanged (same loss value, same gradients) and adds metrics computed from the per-sample probability
ratio rho = pi_current(a|s) / pi_behaviour(a|s) of the joint 6-d action, where pi_behaviour is the policy that
collected the batch (the policy before the batch's updates) and pi_current the policy at the minibatch step:

  approx_kl          mean of (rho - 1) - log rho   (the usual non-negative estimator of KL(behaviour || current))
  ratio_out_<e>      fraction of samples with |rho - 1| > e, for e in BANDS (a common scale for every cell)
  clip_frac          the same fraction at the run's own clip_eps (fraction of ratios PPO clips)

brax averages loss metrics over every minibatch step of every epoch of every batch between two log points, so each
logged value is a mean over the updates of a batch (0 at the first minibatch step, largest at the last), as in the
usual PPO diagnostics. brax already logs `kl_mean`, the exact KL between the two Gaussians (pre-sigmoid, summed over
the 6 action dimensions), averaged the same way.

The target log-probability is read by recording the one call the loss makes to `parametric_action_distribution.
log_prob` (computed inside the same trace), so the policy is not run twice.
"""

from __future__ import annotations

import jax
import jax.numpy as jp

BANDS = (0.03, 0.1, 0.3, 1.0)


def ratio_metrics(target_logp, behaviour_logp, clip_eps):
    """Metrics above from [T, B] log-probabilities (gradients stopped)."""
    logr = jax.lax.stop_gradient(target_logp - behaviour_logp)
    rho = jp.exp(logr)
    out = {"approx_kl": jp.mean(rho - 1.0 - logr),
           "clip_frac": jp.mean((jp.abs(rho - 1.0) > clip_eps).astype(jp.float32))}
    for e in BANDS:
        out[f"ratio_out_{e:g}"] = jp.mean((jp.abs(rho - 1.0) > e).astype(jp.float32))
    return out


def wrap_loss(orig):
    def loss(params, normalizer_params, data, *args, **kw):
        dist = kw["rnn_ppo_network"].parametric_action_distribution
        calls = []
        bound = dist.log_prob

        def recording_log_prob(parameters, actions):
            out = bound(parameters, actions)
            calls.append(out)
            return out

        dist.log_prob = recording_log_prob     # instance attribute shadows the class method for this call only
        try:
            total, metrics = orig(params, normalizer_params, data, *args, **kw)
        finally:
            del dist.log_prob
        assert len(calls) == 1, f"expected one log_prob call in the PPO loss, got {len(calls)}"
        behaviour = jp.swapaxes(data.extras["policy_extras"]["log_prob"], 0, 1)   # [B, T] -> [T, B] as in the loss
        return total, {**metrics, **ratio_metrics(calls[0], behaviour, kw["clipping_epsilon"])}

    loss.__wrapped__ = orig
    return loss


def install():
    import brax.training.agents.recurrent_ppo.losses as L
    if not hasattr(L.compute_rnn_ppo_loss, "__wrapped__"):
        L.compute_rnn_ppo_loss = wrap_loss(L.compute_rnn_ppo_loss)


PRINT_KEYS = ("kl_mean", "approx_kl", "ratio_out_0.1", "ratio_out_0.3", "v_loss", "learning_rate")


def install_print():
    """exp_51: also print the policy-change metrics of every log point to stdout (MTA's metrics.csv keeps only the
    columns of the first, evaluation-only row, so these reach disk only in metrics_history.pkl at the end of a run).
    Wraps brax recurrent_ppo.train.train's progress_fn; training is unchanged."""
    import brax.training.agents.recurrent_ppo.train as T
    if hasattr(T.train, "__wrapped__"):
        return
    orig = T.train

    def train(*args, progress_fn=None, **kw):
        def pf(step, metrics):
            got = [k for k in PRINT_KEYS if f"training/{k}" in metrics]
            if got:
                print(f"policy_change step {int(step)} " + " ".join(
                    f"{k}={float(metrics['training/' + k]):.5g}" for k in got), flush=True)
            return progress_fn(step, metrics)
        return orig(*args, progress_fn=pf if progress_fn is not None else None, **kw)

    train.__wrapped__ = orig
    T.train = train
