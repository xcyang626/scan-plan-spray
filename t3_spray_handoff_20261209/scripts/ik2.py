# -*- coding: utf-8 -*-
"""Fast analytic FK/Jacobian + damped-least-squares IK for the T3 nozzle chain."""
import numpy as np
import tiangong3_kinematics as T3

CHAIN = T3.WAIST + T3.ARM_R
LO = np.array([j[3] for j in CHAIN])
HI = np.array([j[4] for j in CHAIN])
# deployment waist axis limits (manifest): yaw +-2.2, roll/pitch +-0.65
LO[:3] = np.maximum(LO[:3], [-2.2, -0.65, -0.65])
HI[:3] = np.minimum(HI[:3], [2.2, 0.65, 0.65])
TOOL_AXIS = np.array(T3.NOZZLE_AXIS, float)
LAT = np.array([1.0, 0.0, 0.0])      # wrist lateral axis (gun body "up")


def _rpy_R(rpy):
    rx, ry, rz = rpy
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rx @ Ry @ Rz


def _axis_R(ax, q):
    c, s = np.cos(q), np.sin(q)
    if ax == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if ax == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def fk_jac(q, pz, tool):
    """Return nozzle point, spray axis, lateral axis, 6x10 J, 1x10 J_lat."""
    p = np.array([0.0, 0.0, pz])
    R = np.eye(3)
    n = len(CHAIN)
    axes = np.zeros((n, 3))
    origins = np.zeros((n, 3))
    for k, (xyz, rpy, ax, lo, hi) in enumerate(CHAIN):
        p = p + R @ np.array(xyz)
        R = R @ _rpy_R(rpy)
        unit = np.zeros(3)
        unit["xyz".index(ax)] = 1.0
        axes[k] = R @ unit
        origins[k] = p
        R = R @ _axis_R(ax, q[k])
    pn = p + R @ tool
    an = R @ TOOL_AXIS
    lat = R @ LAT
    J = np.zeros((6, n))
    Jl = np.zeros(n)
    for k in range(n):
        J[:3, k] = np.cross(axes[k], pn - origins[k])
        # rotation-vector derivative: joint axis, projected off the spray axis
        J[3:, k] = axes[k] - an * np.dot(an, axes[k])
        Jl[k] = np.dot(axes[k], an)
    return pn, an, lat, J, Jl, R


def _rotvec(a, b):
    v = np.cross(a, b)
    s = np.linalg.norm(v)
    c = float(np.dot(a, b))
    if s < 1e-12:
        return np.zeros(3)
    return v * (np.arctan2(s, c) / s)


def solve(target, pz, tool, seed, axis_t=(1.0, 0.0, 0.0), roll_ref=None,
          q_ref=None, w_roll=0.2, w_null=0.10, w_pos=8.0, iters=80,
          tol=1e-6, lam=2e-3, lo=None, hi=None, max_step=0.15,
          w_ref=0.0):
    """DLS IK. Primary: nozzle position + spray axis. Secondary: gun roll.
    Nullspace: pull toward q_ref (posture) and the previous q (smoothness)."""
    lo = LO if lo is None else lo
    hi = HI if hi is None else hi
    q = np.clip(np.asarray(seed, float).copy(), lo, hi)
    target = np.asarray(target, float)
    axis_t = np.asarray(axis_t, float) / np.linalg.norm(axis_t)
    q_ref = q.copy() if q_ref is None else np.asarray(q_ref, float)
    roll_ref = None if roll_ref is None else np.asarray(roll_ref, float) / np.linalg.norm(roll_ref)
    n = len(CHAIN)
    for it in range(iters):
        p, a, lat, J, Jl, R = fk_jac(q, pz, tool)
        ep = target - p
        rv = _rotvec(a, axis_t)
        rows = [w_pos * J[:3], J[3:]]
        e = [w_pos * ep, rv]
        if roll_ref is not None:
            # roll error: rotate lat toward roll_ref about the spray axis
            # use the component of roll_ref perpendicular to a
            rr = roll_ref - a * np.dot(a, roll_ref)
            nrr = np.linalg.norm(rr)
            if nrr > 1e-9:
                rr /= nrr
                ang = np.arctan2(np.dot(np.cross(lat, rr), a), np.dot(lat, rr))
                # numeric Jacobian of the roll angle
                rows.append(w_roll * Jl[None, :])
                e.append(np.array([w_roll * ang]))
        if w_ref > 0 and q_ref is not None:
            rows.append(w_ref * np.eye(n))
            e.append(w_ref * (q_ref - q))
        Jw = np.vstack(rows)
        ew = np.concatenate(e)
        JtJ = Jw.T @ Jw + lam * np.eye(n)
        Jpinv = np.linalg.solve(JtJ, Jw.T)
        dq = Jpinv @ ew
        N = np.eye(n) - Jpinv @ Jw
        dq += N @ (w_null * (q_ref - q))
        q = np.clip(q + np.clip(dq, -max_step, max_step), lo, hi)
    p, a, lat, J, Jl, R = fk_jac(q, pz, tool)
    return q, float(np.linalg.norm(target - p)), float(np.degrees(np.arccos(np.clip(np.dot(a, axis_t), -1, 1))))


def margin(q, lo=None, hi=None):
    lo = LO if lo is None else lo
    hi = HI if hi is None else hi
    return float(np.min(np.minimum(q - lo, hi - q)))
