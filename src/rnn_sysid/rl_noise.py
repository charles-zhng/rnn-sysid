"""Action noise for the two missing cells of the gradient-type x noise design on task 2 (exp_36, plan step 3).

1. RL under fixed low noise (`train_variants.py --fixed-std s`): the policy keeps its usual output layer (12 outputs:
   6 command means and 6 noise-scale logits, so the starting weights are those of the standard RL runs), but the
   sampling distribution ignores the noise-scale half and uses the constant pre-sigmoid SD `s`:
   action = sigmoid(mean + s * eps), eps ~ N(0, 1) redrawn every step. Wrapped here; brax is not modified.

2. Supervised training under RL's measured noise schedule (`train_supervised.py --noise-schedule FILE`): the
   pre-sigmoid SD of the command noise is a function of training progress (fraction of updates done) and of the
   trial phase (before / after the go cue) and muscle, read from a JSON table made by
   `scripts/codol_rl_noise_schedule.py` from the 16 RL `codol` runs:
       {"progress": [K], "std": [K][2][6]}       (phase 0 = before the go cue, 1 = from the go cue on)
   Linear interpolation in progress between table rows; the go cue is at `mn_codol.GO_STEP`.
"""

from __future__ import annotations

import json

import jax
import jax.numpy as jp
from brax.training import distribution


class FixedScaleSigmoidDistribution(distribution.NormalSigmoidDistribution):
    """brax's sigmoid-squashed Normal with the same parameter layout ([loc, scale logits]) whose scale is the
    constant `std` instead of softplus(scale logits) + min_std."""

    def __init__(self, event_size: int, std: float):
        super().__init__(event_size=event_size)
        self.fixed_std = float(std)

    def create_dist(self, parameters):
        loc, _ = jp.split(parameters, 2, axis=-1)
        return distribution._NormalDistribution(loc=loc, scale=jp.full_like(loc, self.fixed_std))


def fixed_std_networks(networks, std: float):
    """`networks` (brax RNNPPONetworks with a sigmoid_normal head) sampling with the constant pre-sigmoid SD `std`."""
    old = networks.parametric_action_distribution
    assert isinstance(old, distribution.NormalSigmoidDistribution), type(old)
    n_act = old.param_size // 2
    return networks.replace(parametric_action_distribution=FixedScaleSigmoidDistribution(n_act, std))


def load_schedule(path):
    """(progress [K], std [K, 2, 6]) as float32 arrays from a schedule JSON."""
    d = json.loads(open(path).read())
    prog = jp.asarray(d["progress"], jp.float32)
    std = jp.asarray(d["std"], jp.float32)
    assert prog.ndim == 1 and std.shape == (prog.shape[0], 2, 6), (prog.shape, std.shape)
    return prog, std


def schedule_at(progress, prog, std):
    """[2, 6] pre-sigmoid SD at training progress `progress` (0..1), linear interpolation between table rows."""
    flat = std.reshape(std.shape[0], -1)
    out = jax.vmap(lambda col: jp.interp(progress, prog, col), in_axes=1)(flat)
    return out.reshape(std.shape[1:])


def per_step_sd(sd_phase, T: int, go_step: int):
    """[T, 6] SD per control step from the [2, 6] phase table: the command of step k is computed from the
    observation after k steps, whose go-cue channel is 1 from k = go_step on."""
    after = (jp.arange(T) >= go_step)[:, None]
    return jp.where(after, sd_phase[1][None], sd_phase[0][None])
