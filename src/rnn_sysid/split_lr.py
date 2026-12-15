"""exp_51: separate learning rates for the policy (actor) and the critic in brax recurrent PPO, without editing brax.

brax builds ONE optimizer over RNNPPONetworkParams(policy, value): optax.chain(clip_by_global_norm(max_grad_norm),
inject_hyperparams(adam)(learning_rate)), and with the LINEAR schedule writes the actor's learning rate
lr(progress) = lr0 + (lrf - lr0) * progress into the last chain state's hyperparams["learning_rate"] before every
minibatch step (brax/training/agents/ppo/optimizer.py::linear_learning_rate).

`install(actor, critic)` replaces the name `optax` inside brax's recurrent_ppo.train module with a proxy whose
`inject_hyperparams(optax.adam)` returns `split_adam`: brax's injected Adam (same state, same hyperparams dict, so the
schedule still writes the actor's rate into it) whose updates of the `value` subtree are multiplied by
critic_lr(progress) / actor_lr(progress), with progress recovered from the injected actor rate. Adam's moments do not
depend on the learning rate and Adam acts elementwise, so this equals two Adams, one per subtree, with their own rates
(checked in tests/test_exp51_split_lr.py). The global-norm gradient clip stays joint over policy and value, as in brax.
Everything else in the module resolves to the real optax.
"""

from __future__ import annotations

import types

import jax
import jax.numpy as jp
import optax


def critic_over_actor(actor_lr, actor, critic):
    """critic_lr / actor_lr at the progress where the actor's linear schedule gives `actor_lr`.
    actor, critic: (lr0, lr_final) of the two linear schedules."""
    a0, af = actor
    c0, cf = critic
    if a0 == af:
        assert c0 == cf, "a constant actor rate needs a constant critic rate (progress cannot be recovered)"
        return jp.asarray(c0 / a0, jp.float32)
    progress = (actor_lr - a0) / (af - a0)
    return (c0 + (cf - c0) * progress) / actor_lr


def split_adam(learning_rate, actor, critic, **adam_kw):
    """inject_hyperparams(adam)(learning_rate) with the `value` updates rescaled to the critic's rate."""
    inner = optax.inject_hyperparams(optax.adam)(learning_rate=learning_rate, **adam_kw)

    def update(updates, state, params=None):
        out, state = inner.update(updates, state, params)
        r = critic_over_actor(state.hyperparams["learning_rate"], actor, critic)
        out = out.replace(value=jax.tree_util.tree_map(lambda u: (u * r).astype(u.dtype), out.value))
        return out, state

    return optax.GradientTransformation(inner.init, update)


class _OptaxProxy(types.ModuleType):
    def __init__(self, actor, critic):
        super().__init__("optax_split_lr_proxy")
        self._actor, self._critic = actor, critic

    def __getattr__(self, name):
        return getattr(optax, name)

    def inject_hyperparams(self, fn, *a, **k):
        if fn is optax.adam and not a and not k:
            return lambda learning_rate, **kw: split_adam(learning_rate, self._actor, self._critic, **kw)
        return optax.inject_hyperparams(fn, *a, **k)


def install(actor, critic):
    """actor, critic: (lr0, lr_final). Call after the PPO config is fixed and before brax builds its optimizer; brax
    must use the LINEAR schedule with these actor values (checked by the caller)."""
    import brax.training.agents.recurrent_ppo.train as T
    T.optax = _OptaxProxy(tuple(map(float, actor)), tuple(map(float, critic)))
