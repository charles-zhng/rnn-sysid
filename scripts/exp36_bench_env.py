"""Env-step throughput of the JAX arm under the wrappers RL training uses (exp_36), 8192 envs, constant command:
raw vmapped env.step; MTA's training_wrapper (full_reset=True: a full env.reset computed every step); the same
wrapper stack with full_reset=False (cost reference only: different semantics). Pass --linalg-solve to time the
old jp.linalg.solve joint acceleration."""
import sys
import time

import jax
import jax.numpy as jp

from rnn_sysid import mn_arm, mn_env

if "--linalg-solve" in sys.argv:
    def joint_acceleration(p, q, qd, torque):
        k = p.m2 * p.l1 * p.l2g * jp.sin(q[1])
        coriolis = jp.array([-k * (2 * qd[0] + qd[1]) * qd[1], k * qd[0] ** 2])
        return jp.linalg.solve(mn_arm.mass_matrix(p, q), torque - coriolis)
    mn_arm.joint_acceleration = joint_acceleration
from motor_task_alignment import train as mta_train
from mujoco_playground._src.wrapper import wrap_for_brax_training

N, STEPS = 8192, 300
base = mn_env.MotorNetReachingEnv("train_center_out")
variants = {
    "raw": (jax.vmap(base.reset), jax.vmap(base.step)),
    "training_wrapper(full_reset=True)": (lambda e: (e.reset, e.step))(mta_train.training_wrapper(base, STEPS)),
    "wrapper(full_reset=False)": (lambda e: (e.reset, e.step))(wrap_for_brax_training(base, episode_length=STEPS, full_reset=False)),
    "varbody training_wrapper": (lambda e: (e.reset, e.step))(mta_train.training_wrapper(mn_env.BodyVariationEnv(base), STEPS)),
}
for name, (reset, step) in variants.items():
    @jax.jit
    def run(state):
        return jax.lax.scan(lambda s, _: (step(s, jp.full((N, 6), 0.1)), None), state, None, length=STEPS)[0]
    state = jax.jit(reset)(jax.random.split(jax.random.PRNGKey(0), N))
    state = jax.block_until_ready(run(state))
    t0 = time.time()
    for _ in range(3):
        state = run(state)
    jax.block_until_ready(state)
    dt = (time.time() - t0) / 3
    print(f"ENV {name} linalg={'--linalg-solve' in sys.argv}: {N * STEPS / dt / 1e6:.2f}e6 env steps/s", flush=True)
