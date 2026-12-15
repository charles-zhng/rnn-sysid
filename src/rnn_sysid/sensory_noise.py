"""Training-time sensory noise on the task 2 (Codol) arm-state channels (exp_57).

Independent Gaussian noise, redrawn at reset and after every step, added to the raw policy observation
obs["state"] (before the observation normaliser) on the arm-state channels only:
    hand x, y (indices 1, 2), 6 muscle lengths (7-12), 6 muscle velocities (13-18)  (mn_codol obs layout)
The go cue (0), start (3, 4) and target (5, 6) stay clean; the critic's privileged observation is not changed.
Per channel, SD = level x that channel's SD over clean reaches (the `sd` file, written by
scripts/exp57_sensory_noise.py obs_sd), so one scalar level sets all channels.

Both trainers wrap their TRAINING env only (`--sensory-noise L --sensory-noise-sd FILE`); evaluation and recording
are noise-free (mn_env.load_checkpoint does not read these settings).
"""
from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np

N_OBS = 19
NOISY_CHANNELS = (1, 2) + tuple(range(7, 19))
CLEAN_CHANNELS = tuple(i for i in range(N_OBS) if i not in NOISY_CHANNELS)
KEY_OFFSET = 30_000       # fold-in offset of the per-step noise keys (DisturbanceEnv uses 10_000 / 20_000)


def load_sd(path) -> np.ndarray:
    """[19] per-channel SD over clean reaches from the obs_sd file."""
    d = json.loads(Path(path).read_text())
    sd = np.asarray(d["sd"], np.float32)
    assert sd.shape == (N_OBS,), sd.shape
    return sd


def noise_std(level: float, sd) -> np.ndarray:
    """[19] noise SD per channel: level x sd on NOISY_CHANNELS, 0 elsewhere."""
    std = np.zeros(N_OBS, np.float32)
    idx = np.asarray(NOISY_CHANNELS)
    std[idx] = float(level) * np.asarray(sd, np.float32)[idx]
    return std


class SensoryNoiseEnv:
    """Env wrapper adding std * N(0, 1) to obs["state"] at reset and after every step. The key comes from the
    episode's info["rng"] folded with KEY_OFFSET + step count, so every episode (and every step) gets a new draw."""

    def __init__(self, env, std):
        self.env = env
        self.std = jp.asarray(np.asarray(std, np.float32))
        assert self.std.shape == (env.observation_size["state"],), (self.std.shape, env.observation_size)

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _noisy(self, state):
        key = jax.random.fold_in(state.info["rng"], KEY_OFFSET + state.info["step_count"])
        obs = state.obs["state"]
        noisy = obs + self.std * jax.random.normal(key, obs.shape, obs.dtype)
        return state.replace(obs={**state.obs, "state": noisy})

    def reset(self, rng):
        return self._noisy(self.env.reset(rng))

    def step(self, state, action):
        return self._noisy(self.env.step(state, action))


def wrap(env, level: float, sd_file):
    """`env` with sensory noise at `level` (level 0: `env` itself, unchanged)."""
    if not level:
        return env
    return SensoryNoiseEnv(env, noise_std(level, load_sd(sd_file)))


def study_entry(level: float, sd_file) -> dict:
    """config.json `study` keys for a run trained with sensory noise ({} at level 0)."""
    if not level:
        return {}
    return {"sensory_noise_level": float(level), "sensory_noise_sd_file": str(sd_file)}
