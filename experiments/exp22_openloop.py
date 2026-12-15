"""Exp 22: open-loop twins with matched kinematics. Can recordings tell a feedback controller from an autonomous one?
--stage train: for one trained network, record its noise-free commands to the 8 targets, train an open-loop GRU
  twin to reproduce them (rnn_sysid.openloop), check that the twin's mean hand path matches, and save
  checkpoints/openloop/gru64_<regime>_s<seed>.npz (params + replay context) and a _check.json.
--stage sim: exp5 signatures for the twin (regime "ol-<regime>"), natural and force conditions, both bodies,
  written to results/exp22_openloop/sig/. Originals' signatures come from the exp5 run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.argv, _argv = [sys.argv[0]], sys.argv
import exp5_discrimination as e5  # noqa: E402
import jax  # noqa: E402

from rnn_sysid import armexp, openloop  # noqa: E402


def nominal(sys_, n, gain=1.0, replay=None, noise=False, N=8):
    saved = (e5.N_TRIALS, e5.EPS, e5.SIGMA_Q, e5.FB_GAIN, e5.REPLAY)
    e5.N_TRIALS, e5.FB_GAIN, e5.REPLAY = N, gain, replay
    if not noise:
        e5.EPS, e5.SIGMA_Q = 0.0, 0.0
    rng = np.random.default_rng(0); d = rng.normal(size=(n, 1)); d /= np.linalg.norm(d)
    dirs, o, _ = e5.simulate(sys_, {}, jax.random.PRNGKey(5), np.arange(3), d)
    e5.N_TRIALS, e5.EPS, e5.SIGMA_Q, e5.FB_GAIN, e5.REPLAY = saved
    return np.asarray(dirs), o


def hold_dev(fin, dirs):
    mu = np.stack([fin[dirs == g].mean(0) for g in range(8)])
    return 1000 * np.sqrt(np.mean(np.sum((fin[:, 160:] - mu[dirs][:, 160:]) ** 2, -1))), mu


def train_one(a):
    orig = armexp.ArmSystem.load(a.size, a.regime, a.seed)
    _, o = nominal(orig, orig.n)
    blind = openloop.blind_obs(o["obs"], o["finger"])
    X = np.asarray(openloop.features(blind)); U = np.asarray(o["u"])
    params, err = openloop.train(X, U, n=orig.n, steps=a.steps, seed=a.seed, log=lambda m: print(m, flush=True))
    out = armexp.openloop_path(a.size, a.regime, a.seed); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, blind=blind, **params)
    twin = armexp.ArmSystem.load(a.size, "ol-" + a.regime, a.seed)
    _, ot = nominal(twin, twin.n, gain=0.0, replay=blind)
    path_err = 1000 * np.sqrt(np.sum((np.asarray(ot["finger"]) - np.asarray(o["finger"])) ** 2, -1))
    d_o, on = nominal(orig, orig.n, noise=True, N=400)
    d_t, tn = nominal(twin, twin.n, gain=0.0, replay=blind, noise=True, N=400)
    hd_o, mu_o = hold_dev(np.asarray(on["finger"]), d_o); hd_t, mu_t = hold_dev(np.asarray(tn["finger"]), d_t)
    chk = {"train_rms_err": err, "noise_free_path_err_mm_max": float(path_err.max()),
           "noise_free_path_err_mm_mean": float(path_err.mean()),
           "noisy_mean_path_err_mm_max": float(1000 * np.sqrt(np.sum((mu_t - mu_o) ** 2, -1)).max()),
           "hold_dev_mm_original": float(hd_o), "hold_dev_mm_twin": float(hd_t)}
    print(json.dumps(chk), flush=True)
    out.with_name(out.stem + "_check.json").write_text(json.dumps(chk, indent=1))


def train_closed(a):
    """Closed-loop control twin: same architecture and supervised training as the open-loop twin, but it receives the
    sensory channels. Behavior cloning on the original's noisy rollouts (256 natural + 256 with 3 N force noise)."""
    orig = armexp.ArmSystem.load(a.size, a.regime, a.seed)
    obs, us = [], []
    for cond, seed in (("natural", 11), ("force", 12)):
        saved = e5.N_TRIALS; e5.N_TRIALS = 256
        rng = np.random.default_rng(0); d = rng.normal(size=(orig.n, 1)); d /= np.linalg.norm(d)
        _, o, _ = e5.simulate(orig, e5.CONDS[cond], jax.random.PRNGKey(seed), np.arange(3), d)
        e5.N_TRIALS = saved
        obs.append(np.asarray(o["obs"])); us.append(np.asarray(o["u"]))
    obs, U = np.concatenate(obs), np.concatenate(us)
    mu, sd = obs[..., 0:4].reshape(-1, 4).mean(0), obs[..., 0:4].reshape(-1, 4).std(0) + 1e-6
    X = np.asarray(openloop.features_closed(obs, mu, sd))
    params, err = openloop.train(X, U, n=orig.n, steps=a.steps, seed=a.seed, log=lambda m: print(m, flush=True))
    out = armexp.openloop_path(a.size, a.regime, a.seed); out = out.with_name(out.stem + "_cl.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, mu=mu, sd=sd, **params)
    twin = armexp.ArmSystem.load(a.size, "cl-" + a.regime, a.seed)
    _, on = nominal(orig, orig.n); _, tn = nominal(twin, twin.n)
    path_err = 1000 * np.sqrt(np.sum((np.asarray(tn["finger"]) - np.asarray(on["finger"])) ** 2, -1))
    d_o, oo = nominal(orig, orig.n, noise=True, N=400); d_t, tt = nominal(twin, twin.n, noise=True, N=400)
    hd_o, mu_o = hold_dev(np.asarray(oo["finger"]), d_o); hd_t, mu_t = hold_dev(np.asarray(tt["finger"]), d_t)
    chk = {"train_rms_err": err, "noise_free_path_err_mm_max": float(path_err.max()),
           "noise_free_path_err_mm_mean": float(path_err.mean()),
           "noisy_mean_path_err_mm_max": float(1000 * np.sqrt(np.sum((mu_t - mu_o) ** 2, -1)).max()),
           "hold_dev_mm_original": float(hd_o), "hold_dev_mm_twin": float(hd_t)}
    print(json.dumps(chk), flush=True)
    out.with_name(out.stem + "_check.json").write_text(json.dumps(chk, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["train", "sim", "train_cl", "sim_cl"], required=True)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--regime", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=3000)
    a = ap.parse_args(_argv[1:])
    if a.stage == "train":
        train_one(a)
        return
    if a.stage == "train_cl":
        train_closed(a)
        return
    e5.CONDS = {c: e5.CONDS[c] for c in ("natural", "force")}
    e5.OUT = ROOT / "results" / "exp22_openloop"
    a.regime = ("cl-" if a.stage == "sim_cl" else "ol-") + a.regime
    e5.run_sim(a, lambda m: print(m, flush=True))


if __name__ == "__main__":
    main()
