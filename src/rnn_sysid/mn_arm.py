"""JAX port of MotorNet's two-joint, six-muscle arm (RigidTendonArm26 + MujocoHillMuscle + TwoDofArm).

Ported from MotorNet v0.3.0 (motornet/{effector,muscle,skeleton}.py, commit ad60674). Pure functions of
one arm (no batch axis; vmap outside), differentiable in reverse mode, no MuJoCo.

    state  = ArmState(q[2] joint angles (rad: shoulder, elbow), qd[2], act[6] muscle activations)
    step(p, state, u[6] in [0, 1], hand_force[2] (N)) -> state after one control step (n_ministeps Euler steps)

Muscle order: shoulder flexor, shoulder extensor, elbow flexor, elbow extensor, biarticular flexor,
biarticular extensor (MotorNet: pectoralis, deltoid, brachioradialis, tricepslat, biceps, tricepslong).

Differences from MotorNet, both deliberate:
  * The muscle force is computed from the current state (activation, length, velocity). MotorNet stores the
    force in the muscle state, computed from the new activation and the previous ministep's geometry, so
    its force lags the geometry by one ministep. Here the state (q, qd, act) is Markov.
  * `linearize(p, q_home)` gives the constant-moment-arm geometry of MTA's MuJoCo copy (arm26_motornet.xml).
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jp
import numpy as np


class Arm(NamedTuple):
    """Parameters. Skeleton (TwoDofArm), muscle path polynomials (RigidTendonArm26), muscle (MujocoHillMuscle)."""
    m1: float = 1.82          # link masses (kg)
    m2: float = 1.43
    l1g: float = 0.135        # link centre-of-mass distances from the proximal joint (m)
    l2g: float = 0.165
    i1: float = 0.051         # link inertias about the centre of mass (kg m^2)
    i2: float = 0.057
    l1: float = 0.309         # link lengths (m)
    l2: float = 0.333
    damping: float = 0.0      # joint damping (N m s / rad)
    q_lo: tuple = (0.0, 0.0)                                   # joint limits (rad)
    q_hi: tuple = (float(np.deg2rad(135.0)), float(np.deg2rad(155.0)))
    # musculotendon length = sum_j (a1 + a2 * q'_j) * q'_j + a0, with q' = q - a3;  rows: joint, columns: muscle
    a0: tuple = (0.151, 0.2322, 0.2859, 0.2355, 0.3329, 0.2989)
    a1: tuple = ((-0.03, 0.03, 0.0, 0.0, -0.03, 0.03), (0.0, 0.0, -0.014, 0.025, -0.016, 0.03))
    a2: tuple = ((0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (0.0, 0.0, -4e-3, -2.2e-3, -5.7e-3, -3.2e-3))
    a3: tuple = (float(np.pi / 2), 0.0)
    f0: tuple = (838.0, 1207.0, 1422.0, 1549.0, 414.0, 603.0)      # maximum isometric force (N)
    l0_ce: tuple = (0.134, 0.140, 0.092, 0.093, 0.137, 0.127)      # optimal muscle length (m)
    l0_se: tuple = (0.039, 0.066, 0.172, 0.187, 0.204, 0.217)      # tendon length (m)
    lmin: float = 0.5         # operating range of the normalized muscle length
    lmax: float = 1.6
    vmax: float = 1.5         # shortening velocity (m/s) at which the active force is zero (MotorNet convention)
    fvmax: float = 1.2        # active force at saturating lengthening velocity, relative to f0
    passive: float = 1.0      # coefficient on the passive (parallel elastic) force; 0 turns it off
    l0_pe: float = 1.3        # passive force at normalized length (1 + lmax) / 2 is 0.25 * l0_pe * f0
    tau_act: float = 0.01     # activation / deactivation time constants (s)
    tau_deact: float = 0.04
    min_act: float = 0.0
    dt: float = 0.01          # control step (s)
    n_ministeps: int = 5      # Euler steps per control step


class ArmState(NamedTuple):
    q: jax.Array
    qd: jax.Array
    act: jax.Array


def linearize(p: Arm, q_home) -> Arm:
    """Same arm with constant moment arms: the muscle paths are linearized at posture `q_home`."""
    a1, a2, a3 = np.asarray(p.a1), np.asarray(p.a2), np.asarray(p.a3)
    qp = np.asarray(q_home, dtype=float) - a3
    moment = 2 * a2 * qp[:, None] + a1
    length = np.sum((a1 + a2 * qp[:, None]) * qp[:, None], 0) + np.asarray(p.a0)
    a0 = length - moment.T @ qp
    return p._replace(a0=tuple(a0.tolist()), a1=tuple(map(tuple, moment.tolist())), a2=tuple(map(tuple, (0 * a2).tolist())))


def geometry(p: Arm, q, qd):
    """Musculotendon length (6,), lengthening velocity (6,), moment arms (2, 6) = d length / d q."""
    qp = (q - jp.asarray(p.a3))[:, None]
    a1, a2 = jp.asarray(p.a1), jp.asarray(p.a2)
    moment = 2 * a2 * qp + a1
    length = jp.sum((a1 + a2 * qp) * qp, 0) + jp.asarray(p.a0)
    return length, qd @ moment, moment


def _bump(L, lmin, mid, lmax):
    """MuJoCo's skewed bump (quadratic spline): 0 outside (lmin, lmax), 1 at mid."""
    left, right = 0.5 * (lmin + mid), 0.5 * (mid + lmax)
    out = (L <= lmin) | (L >= lmax)
    x = jp.where(L < left, (L - lmin) / (left - lmin),
                 jp.where(L < mid, (mid - L) / (mid - left),
                          jp.where(L < right, (L - mid) / (right - mid), (lmax - L) / (lmax - right))))
    half = 0.5 * x * x
    return jp.where(out, 0.0, jp.where((L < left) | (L >= right), half, 1.0 - half))


def muscle_curves(p: Arm, length, velocity):
    """Normalized muscle length, and the passive force-length, active force-length and force-velocity factors."""
    L = jp.maximum(length - jp.asarray(p.l0_se), 0.001) / jp.asarray(p.l0_ce)
    V = velocity / p.vmax
    b = 0.5 * (1.0 + p.lmax)
    x = jp.where(L <= b, (L - 1.0) / (b - 1.0), (L - b) / (b - 1.0))
    flpe = jp.where(L <= 1.0, 0.0, jp.where(L <= b, 0.25 * p.l0_pe * x ** 3, 0.25 * p.l0_pe * (1.0 + 3.0 * x)))
    flce = _bump(L, p.lmin, 1.0, p.lmax) + 0.15 * _bump(L, p.lmin, 0.5 * (p.lmin + 0.95), 0.95)
    c = p.fvmax - 1.0
    fvce = jp.where(V <= -1.0, 0.0,
                    jp.where(V <= 0.0, (V + 1.0) ** 2, jp.where(V <= c, p.fvmax - (c - V) ** 2 / c, p.fvmax)))
    return L, flpe, flce, fvce


def muscle_force(p: Arm, act, length, velocity):
    """Tension of each muscle (N, >= 0)."""
    _, flpe, flce, fvce = muscle_curves(p, length, velocity)
    return (act * flce * fvce + p.passive * flpe) * jp.asarray(p.f0)


def activation_rate(p: Arm, u, act):
    """d act / dt (Thelen 2003, as in MuJoCo): faster rise than decay, both depending on the activation level."""
    u, act = jp.clip(u, p.min_act, 1.0), jp.clip(act, p.min_act, 1.0)
    scale = 0.5 + 1.5 * act
    return (u - act) / jp.where(u > act, p.tau_act * scale, p.tau_deact / scale)


def hand_jacobian(p: Arm, q):
    """d hand position / d q, shape (2 xy, 2 joints)."""
    s1, c1, s12, c12 = jp.sin(q[0]), jp.cos(q[0]), jp.sin(q[0] + q[1]), jp.cos(q[0] + q[1])
    return jp.array([[-p.l1 * s1 - p.l2 * s12, -p.l2 * s12], [p.l1 * c1 + p.l2 * c12, p.l2 * c12]])


def hand(p: Arm, q, qd):
    """Hand position (2,) relative to the shoulder and hand velocity (2,)."""
    pos = jp.array([p.l1 * jp.cos(q[0]) + p.l2 * jp.cos(q[0] + q[1]), p.l1 * jp.sin(q[0]) + p.l2 * jp.sin(q[0] + q[1])])
    return pos, hand_jacobian(p, q) @ qd


def inverse_kinematics(p: Arm, xy):
    """Joint angles that put the hand at `xy` (elbow flexed, 0 < elbow < pi)."""
    c = (jp.sum(xy ** 2) - p.l1 ** 2 - p.l2 ** 2) / (2 * p.l1 * p.l2)
    elbow = jp.arccos(jp.clip(c, -1.0, 1.0))
    shoulder = jp.arctan2(xy[1], xy[0]) - jp.arctan2(p.l2 * jp.sin(elbow), p.l1 + p.l2 * jp.cos(elbow))
    return jp.array([shoulder, elbow])


def mass_matrix(p: Arm, q):
    c2 = jp.cos(q[1])
    m11 = p.m1 * p.l1g ** 2 + p.i1 + p.m2 * (p.l2g ** 2 + p.l1 ** 2) + p.i2 + 2 * p.m2 * p.l1 * p.l2g * c2
    m12 = p.m2 * p.l2g ** 2 + p.i2 + p.m2 * p.l1 * p.l2g * c2
    m22 = p.m2 * p.l2g ** 2 + p.i2
    return jp.array([[m11, m12], [m12, m22]])


def joint_torque(p: Arm, s: ArmState, hand_force):
    """Torque on the joints from the muscles, joint damping and a force on the hand; also the muscle tensions."""
    length, velocity, moment = geometry(p, s.q, s.qd)
    force = muscle_force(p, s.act, length, velocity)
    return -moment @ force - p.damping * s.qd + hand_jacobian(p, s.q).T @ hand_force, force


def joint_acceleration(p: Arm, q, qd, torque):
    k = p.m2 * p.l1 * p.l2g * jp.sin(q[1])
    coriolis = jp.array([-k * (2 * qd[0] + qd[1]) * qd[1], k * qd[0] ** 2])
    # closed-form solve of the symmetric 2x2 system (a batched jp.linalg.solve is an LU call per arm)
    m = mass_matrix(p, q)
    a, b, c = m[0, 0], m[0, 1], m[1, 1]
    r = torque - coriolis
    det = a * c - b * b
    return jp.stack([(c * r[0] - b * r[1]) / det, (a * r[1] - b * r[0]) / det])


def ministep(p: Arm, s: ArmState, u, hand_force, dt) -> ArmState:
    """One explicit Euler step (MotorNet's integrator): positions move with the old velocity; joints stop at limits."""
    torque, _ = joint_torque(p, s, hand_force)
    qd = s.qd + dt * joint_acceleration(p, s.q, s.qd, torque)
    q = s.q + dt * s.qd
    lo, hi = jp.asarray(p.q_lo), jp.asarray(p.q_hi)
    qd = jp.where(((qd < 0) & (q <= lo)) | ((qd > 0) & (q >= hi)), 0.0, qd)
    act = jp.clip(s.act + dt * activation_rate(p, u, s.act), p.min_act, 1.0)
    return ArmState(jp.clip(q, lo, hi), qd, act)


def step(p: Arm, s: ArmState, u, hand_force=None) -> ArmState:
    """One control step: `n_ministeps` Euler steps with the command and the hand force held constant."""
    hand_force = jp.zeros(2) if hand_force is None else hand_force
    u = jp.clip(u, p.min_act, 1.0)
    for _ in range(p.n_ministeps):
        s = ministep(p, s, u, hand_force, p.dt / p.n_ministeps)
    return s


def rest_state(p: Arm, q) -> ArmState:
    """Arm at rest at posture q with minimum activation (MotorNet's reset)."""
    q = jp.asarray(q, dtype=jp.result_type(float))
    return ArmState(q, jp.zeros(2, q.dtype), jp.full(6, p.min_act, q.dtype))
