#!/usr/bin/env python3
"""Interactive MuJoCo replay of the retimed T3 trajectory (colleague's plan).

Run (desktop, needs DISPLAY):
  ~/miniconda3/envs/mujoco/bin/python play.py                # 33-137 s, loop
  ~/miniconda3/envs/mujoco/bin/python play.py --start 0 --end 170 --no-loop
"""
import argparse, time
import numpy as np
import mujoco
import mujoco.viewer
import scene


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=float, default=33.0)
    ap.add_argument("--end", type=float, default=137.0)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--no-loop", dest="loop", action="store_false", default=True)
    ap.add_argument("--no-markers", dest="markers", action="store_false", default=True)
    a = ap.parse_args()
    path = scene.build()
    m = mujoco.MjModel.from_xml_path(path)
    d = mujoco.MjData(m)
    z = np.load(__file__.rsplit("/", 1)[0] + "/qpos_retimed_100hz.npz")
    qpos = z["qpos"]; tcp = z["tcp"]; imp = z["impact"]; on = z["spray_on"]
    assert m.nq == qpos.shape[1], (m.nq, qpos.shape)
    i0 = max(0, int(round(a.start * 100)))
    i1 = min(len(qpos) - 1, int(round(a.end * 100)))
    print(f"replay {a.start:.1f}-{a.end:.1f}s  frames {i1-i0+1}  speed {a.speed:g}x  "
          f"loop={a.loop}  markers={a.markers}")

    with mujoco.viewer.launch_passive(m, d) as v:
        v.cam.lookat[:] = [0.85, 0.0, 1.05]
        v.cam.distance = 2.6
        v.cam.azimuth = 270.0
        v.cam.elevation = -8.0
        v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONVEXHULL] = 0
        k = i0
        t0 = time.monotonic()
        while v.is_running():
            target = t0 + (k - i0) * 0.01 / a.speed
            now = time.monotonic()
            if now < target:
                time.sleep(min(0.002, target - now))
                continue
            d.qpos[:] = qpos[k]
            mujoco.mj_forward(m, d)
            if a.markers:
                scn = v.user_scn
                scn.ngeom = 0
                def sph(pos, r, rgba):
                    if scn.ngeom >= scn.maxgeom:
                        return
                    g = scn.geoms[scn.ngeom]
                    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE,
                                        np.array([r, r, r]), np.asarray(pos, float),
                                        np.eye(3).ravel(), np.asarray(rgba, float))
                    scn.ngeom += 1
                sph(tcp[k], 0.018, [0.1, 1.0, 0.2, 0.9])
                if on[k]:
                    u = np.linspace(0.0, 1.0, 12)
                    for uu in u[1:-1]:
                        sph(tcp[k] * (1 - uu) + imp[k] * uu, 0.006, [1.0, 0.85, 0.1, 0.45])
                    sph(imp[k], 0.022, [1.0, 0.2, 0.1, 0.9])
            v.sync()
            k += 1
            if k > i1:
                if a.loop:
                    k = i0; t0 = time.monotonic()
                else:
                    print("replay finished"); break
    print("viewer closed")


if __name__ == "__main__":
    main()
