# -*- coding: utf-8 -*-
"""Reachability probe: can the real T3 URDF hold a clean panel at x=0.57
(standoff 0.43 from wall x=1.0) with spray axis +x, for the documented
0.565 x 0.60 panel and the 0.695-0.85 pelvis profile?"""
import numpy as np
import tiangong3_kinematics as T3

CHAIN = T3.WAIST + T3.ARM_R
LO = np.array([j[3] for j in CHAIN]); HI = np.array([j[4] for j in CHAIN])
TOOL = np.array(T3.NOZZLE_OFFSET)      # try (0,0.1,0) and old gun
AXIS = np.array(T3.NOZZLE_AXIS)


def fk(q, pz, tool):
    p, R = T3.fk_end(CHAIN, q, pelvis_z=pz)
    return p + R @ tool, R @ AXIS, R


def ik(target, pz, tool, seed=None, iters=400, tol=1e-5, lam=1e-3):
    rng = np.random.default_rng(0)
    best = None
    seeds = [seed] if seed is not None else []
    seeds += [np.zeros(10), np.array([0, 0, 0, -1.2, 0.1, 0, -0.3, 0, 0.2, 0]),
              np.array([-0.3, 0, 0, -1.6, -0.2, 0, -0.2, 0, 0.3, 0]),
              np.array([0.3, 0, 0, -1.0, 0.3, 0, -0.5, 0, 0.1, 0])]
    for _ in range(6):
        seeds.append(rng.uniform(LO, HI) * 0.6)
    for q in seeds:
        q = np.clip(np.asarray(q, float), LO, HI)
        for it in range(iters):
            p, a, _ = fk(q, pz, tool)
            ep = target - p
            ea = np.cross(a, np.array([1.0, 0, 0]))       # axis error vs +x
            e = np.concatenate([ep, 0.5 * ea])
            if np.linalg.norm(ep) < tol and np.linalg.norm(ea) < 1e-3:
                break
            J = np.zeros((6, 10))
            h = 1e-6
            for k in range(10):
                dq = np.zeros(10); dq[k] = h
                p2, a2, _ = fk(q + dq, pz, tool)
                J[:3, k] = (p2 - p) / h
                J[3:, k] = (np.cross(a2, np.array([1.0, 0, 0])) - ea) / h
            JtJ = J.T @ J + lam * np.eye(10)
            dq = np.linalg.solve(JtJ, J.T @ e)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), LO, HI)
        p, a, _ = fk(q, pz, tool)
        err = np.linalg.norm(target - p) + 0.2 * np.linalg.norm(np.cross(a, [1, 0, 0]))
        margin = float(np.min(np.minimum(q - LO, HI - q)))
        if best is None or err < best[0]:
            best = (err, q.copy(), margin)
    return best


if __name__ == "__main__":
    for name, tool in [("urdf(0,0.1,0)", np.array([0., 0.1, 0.])),
                       ("oldgun(-.075,0,-.1162)", np.array([-0.075, 0., -0.1162])),
                       ("airbrush(0,-.075,-.1162)", np.array([0., -0.075, -0.1162]))]:
        print("==", name)
        for pz, z in [(0.85, 1.40), (0.85, 1.30), (0.775, 1.10), (0.695, 0.80), (0.695, 0.90)]:
            for y in (-0.52, -0.28, -0.04):
                err, q, margin = ik(np.array([0.57, y, z]), pz, tool)
                print(f" pz={pz:.3f} y={y:+.2f} z={z:.2f}: err {err*1000:6.1f}mm margin {margin:+.3f} "
                      f"q={np.round(q,2)}")
