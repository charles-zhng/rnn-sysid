"""exp_49: the 'clipped' definition, the phase assignment and the binned sums of rnn_sysid.clip_where."""
import dataclasses

import jax.numpy as jp
import numpy as np

from rnn_sysid import clip_where as cw


def test_clipped_mask_cases():
    eps = 0.1
    ratio = np.array([1.2, 1.2, 0.8, 0.8, 1.05, 0.95, 1.2, 0.8, 1.1, 0.9])
    adv = np.array([1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 0.0, 0.0, 1.0, -1.0])
    # r>1+eps & A>0 clipped; r>1+eps & A<0 not (gradient flows); r<1-eps & A<0 clipped; r<1-eps & A>0 not;
    # inside the band never; A = 0 never; exactly at the edge not clipped
    want = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0], bool)
    assert np.array_equal(cw.clipped_mask(ratio, adv, eps), want)
    assert np.array_equal(np.asarray(cw.clipped_mask(jp.asarray(ratio), jp.asarray(adv), eps)), want)


def test_clipped_mask_equals_zero_gradient():
    """A sample is clipped exactly when d/dr of min(r A, clip(r) A) is 0 (and A != 0)."""
    import jax
    eps = 0.2
    rng = np.random.default_rng(0)
    r = rng.uniform(0.5, 1.5, 500)
    a = rng.normal(size=500)
    g = jax.vmap(jax.grad(lambda r_, a_: jp.minimum(r_ * a_, jp.clip(r_, 1 - eps, 1 + eps) * a_)))(
        jp.asarray(r), jp.asarray(a))
    assert np.array_equal(np.asarray(g) == 0, cw.clipped_mask(r, a, eps))


def test_phase_index():
    step = np.array([0, 19, 20, 20, 50, 300])
    entered = np.array([False, True, False, True, False, True])   # 'entered' before the go cue cannot happen in the env
    assert np.array_equal(cw.phase_index(step, entered), [0, 0, 1, 2, 1, 2])


@dataclasses.dataclass
class _State:
    info: dict

    def replace(self, **kw):
        return dataclasses.replace(self, **kw)


class _ScriptedEnv:
    """Steps the clock and sets `held` from a script, as mn_codol does (held > 0 only after the go cue)."""

    def __init__(self, held):
        self.held = held

    def reset(self, rng):
        return _State({"step_count": 0, "held": 0})

    def step(self, state, action):
        t = state.info["step_count"] + 1
        return _State({"step_count": t, "held": self.held[t]})


def test_phase_flag_env_end_of_reach():
    # hand inside the target at steps 30-31, out at 32-33 (overshoot), back in from 34
    held = np.zeros(60, int)
    held[30:32] = [1, 2]
    held[34:] = np.arange(1, 27)
    env = cw.PhaseFlagEnv(_ScriptedEnv(held))
    s = env.reset(None)
    phases = []
    for _ in range(50):
        phases.append(int(cw.phase_index(np.array(s.info["step_count"]), np.array(s.info["entered"]))))
        s = env.step(s, None)
    phases = np.array(phases)          # phase of the state each action is computed from, steps 0..49
    assert (phases[:20] == 0).all()
    assert (phases[20:30] == 1).all()  # reach until the first step with the hand inside
    assert (phases[30:] == 2).all()    # hold from then on, also while out again at 32-33


def test_bin_index_and_accumulate():
    edges = np.array([0.0, 1.0, 2.0, np.inf])
    x = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 9.0])
    assert np.array_equal(cw.bin_index(x, edges), [0, 0, 1, 1, 2, 2])
    phase = jp.array([0, 1, 1, 2])
    pos = jp.array([True, False, True, True])
    binned = jp.array([0, 1, 1, 2])
    clipped = jp.array([True, False, True, False])
    abs_adv = jp.array([1.0, 2.0, 3.0, 4.0])
    out = jp.array([True, True, True, False])
    s = np.asarray(cw.accumulate(phase, pos, binned, clipped, abs_adv, out, 3))
    assert s.shape == (len(cw.STATS), 3, 2, 3)
    n, c, a, ac, o = s
    assert n.sum() == 4 and c.sum() == 2 and a.sum() == 10 and ac.sum() == 4 and o.sum() == 3
    assert n[1, 0, 1] == 1 and n[1, 1, 1] == 1 and c[1, 1, 1] == 1 and ac[0, 1, 0] == 1
