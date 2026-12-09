# -*- coding: utf-8 -*-
"""Small, robust T3 nozzle IK used for reachability checks and the rebuild.

Task: nozzle point position (3) + spray axis direction (2) + optional gun roll.
Joints: waist yaw/roll/pitch + right arm 7 (10 DoF).
"""
import numpy as np
from scipy.optimize import least_squares
import tiangong3_kinematics as T3

CHAIN = T3.WAIST + T3.ARM_R
LO = np.array([j[3] for j in CHAIN])
HI = np.array([j[4] for j in CHAIN])
# deployment waist axis limits (manifest): yaw +-2.2, roll/pitch +-0.65
LO[:3] = np.maximum(LO[:3], [-2.2, -0.65, -0.65])
HI[:3] = np.minimum(HI[:3], [2.2, 0.65, 0.65])
AXIS = np.array(T3.NOZZLE_AXIS)


def fk(q, pz, tool):
    p, R = T3.fk_end(CHAIN, q, pelvis_z=pz)
    return p + R @ tool, R @ AXIS, R


def _resid(q, pz, tool, target, axis_t, roll_ref, w_roll):
    p, a, R = fk(q, pz, tool)
    # rotation vector that takes a -> axis_t
    v = np.cross(a, axis_t)
    s = np.linalg.norm(v)
    c = float(np.dot(a, axis_t))
    ang = np.arctan2(s, c)
    rv = v * (ang / s) if s > 1e-9 else np.zeros(3)
    r = [*(p - target) * 10.0, *rv]          # position weighted 10x (1 mm ~ 0.01)
    if roll_ref is not None:
        # gun lateral axis (wrist frame +x) should match roll_ref direction
        lat = R @ np.array([1.0, 0.0, 0.0])
        r.append(w_roll * np.linalg.norm(np.cross(lat, roll_ref)))
    return np.array(r)


def solve(target, pz, tool, seed=None, axis_t=(1.0, 0.0, 0.0), roll_ref=None,
          w_roll=0.3, n_seeds=8, reg=0.02):
    target = np.asarray(target, float)
    axis_t = np.asarray(axis_t, float); axis_t /= np.linalg.norm(axis_t)
    rng = np.random.default_rng(1)
    seeds = []
    if seed is not None:
        seeds.append(np.asarray(seed, float))
    # natural row poses: arm forward, slightly bent
    seeds += [np.array([0, 0, 0, -1.5, 0.0, 0, -0.3, 0, 0.4, 0]),
              np.array([0, 0, 0, -1.3, 0.2, 0, -0.5, 0, 0.3, 0]),
              np.array([0, 0, 0, -1.7, -0.2, 0, -0.2, 0, 0.4, 0])]
    for _ in range(n_seeds):
        seeds.append(rng.uniform(LO, HI) * 0.7)
    best = None
    for s in seeds:
        s = np.clip(s, LO + 1e-6, HI - 1e-6)
        # light pull to seed (nullspace style) via extra residual rows
        def fun(q):
            r = _resid(q, pz, tool, target, axis_t, roll_ref, w_roll)
            return np.concatenate([r, reg * (q - s)])
        try:
            sol = least_squares(fun, s, bounds=(LO, HI), max_nfev=300,
                                xtol=1e-12, ftol=1e-12, gtol=1e-12)
        except Exception:
            continue
        q = sol.x
        p, a, _ = fk(q, pz, tool)
        ep = np.linalg.norm(p - target)
        ea = np.degrees(np.arccos(np.clip(np.dot(a, axis_t), -1, 1)))
        score = ep + 0.002 * ea
        if best is None or score < best[0]:
            best = (score, q.copy(), ep, ea)
    return best


def margin(q):
    return float(np.min(np.minimum(q - LO, HI - q)))
