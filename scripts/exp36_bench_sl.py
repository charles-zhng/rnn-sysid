"""Benchmark the supervised trainer (exp_36): `python scripts/exp36_bench_sl.py [--linalg-solve] <train_supervised args>`.
--linalg-solve restores the jp.linalg.solve joint acceleration (the code before the closed-form 2x2 solve)."""
import sys

import jax.numpy as jp

from rnn_sysid import mn_arm, train_supervised

if "--linalg-solve" in sys.argv:
    sys.argv.remove("--linalg-solve")

    def joint_acceleration(p, q, qd, torque):
        k = p.m2 * p.l1 * p.l2g * jp.sin(q[1])
        coriolis = jp.array([-k * (2 * qd[0] + qd[1]) * qd[1], k * qd[0] ** 2])
        return jp.linalg.solve(mn_arm.mass_matrix(p, q), torque - coriolis)

    mn_arm.joint_acceleration = joint_acceleration
    print("joint_acceleration: jp.linalg.solve", flush=True)
train_supervised.main()
