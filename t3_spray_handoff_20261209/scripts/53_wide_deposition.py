# -*- coding: utf-8 -*-
"""Wide-plan MuJoCo deposition with an oblique spray footprint.

Footprint: the cone cross-section is circular; on the wall it is an ellipse
elongated along the tilt by 1/cos(theta); the flux is cos(theta)/d^2.
Modes: --heatmap, --view, --still.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import mujoco
import mujoco.viewer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util as _su
_sp = _su.spec_from_file_location("dep", os.path.join(os.path.dirname(os.path.abspath(__file__)), "40_mujoco_deposition.py"))
dep = _su.module_from_spec(_sp)
_sp.loader.exec_module(dep)

SIGMA = dep.SIGMA
D0 = dep.D0
WALL_X = 1.0
PANEL_Y = (-0.70, 0.20)
PANEL_Z = (0.70, 1.50)
ROWS = [1.44 - (1.44 - 0.76) / 8 * i for i in range(9)]


def make_grid(y0, y1, z0, z1, ny, nz):
    Y = (y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny)[None, :] * np.ones((nz, 1))
    Z = (z0 + (np.arange(nz) + 0.5) * (z1 - z0) / nz)[:, None] * np.ones((1, ny))
    return Y, Z


def footprint(Y, Z, c, a, d):
    ax = float(a[0])
    th = np.arccos(np.clip(ax, -1.0, 1.0))
    ct, st = np.cos(th), np.sin(th)
    if st > 1e-6:
        e1 = (a - np.array([ax, 0.0, 0.0])) / st
    else:
        e1 = np.array([0.0, 1.0, 0.0])
    e2 = np.array([0.0, -e1[2], e1[1]])
    dy = Y - c[1]
    dz = Z - c[2]
    u = dy * e1[1] + dz * e1[2]
    v = dy * e2[1] + dz * e2[2]
    r2 = v * v + (u * ct) ** 2
    return np.exp(-r2 / (2 * SIGMA ** 2)) * ct / (d * d)


def dose_loop(t, qpos, m, data, site, Y, Z, on, off, dt, tile_ids=None):
    dose = np.zeros_like(Y)
    cmap = dep.colormap()
    for k in range(len(t)):
        data.qpos[:] = qpos[k]
        mujoco.mj_forward(m, data)
        if on - 1e-9 <= t[k] <= off + 1e-9:
            p = data.site_xpos[site]
            R = data.site_xmat[site].reshape(3, 3)
            a = -R[:, 2]
            if a[0] > 0.1:
                d = (WALL_X - p[0]) / a[0]
                if d > 0.05:
                    dose += footprint(Y, Z, p + a * d, a, d) * dt
        if tile_ids is not None and (k % 25 == 0 or k == len(t) - 1):
            vmax = max(float(np.percentile(dose, 99.5)), 1e-12)
            cols = cmap(np.clip(dose / vmax, 0, 1))
            m.geom_rgba[tile_ids, :3] = cols[..., :3].reshape(-1, 3)
            m.geom_rgba[tile_ids, 3] = 1.0
    return dose


def main():
    global ROWS, PANEL_Y, PANEL_Z
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--on", type=float, default=7.7)
    ap.add_argument("--off", type=float, default=119.7)
    ap.add_argument("--heatmap", action="store_true")
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--still", action="store_true")
    ap.add_argument("--still-t", type=float, default=60.0)
    ap.add_argument("--speed", type=float, default=1.5)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--view-hold", type=float, default=0.0,
                    help="after playback, keep the final painted wall on screen (s)")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=0.0, help="0 = CSV duration")
    ap.add_argument("--ny", type=int, default=44)
    ap.add_argument("--nz", type=int, default=42)
    ap.add_argument("--row-z", type=float, nargs="+", default=None)
    ap.add_argument("--panel-y", type=float, nargs=2, default=None)
    ap.add_argument("--panel-z", type=float, nargs=2, default=None)
    a = ap.parse_args()
    if a.row_z:
        ROWS = [float(x) for x in a.row_z]
    if a.panel_y:
        PANEL_Y = tuple(a.panel_y)
    if a.panel_z:
        PANEL_Z = tuple(a.panel_z)
    os.makedirs(a.out_dir, exist_ok=True)
    t, qpos, q, pz = dep.load_qpos(a.csv)
    dt = float(np.median(np.diff(t)))
    y0, y1 = -0.85, 0.35
    z0 = min(PANEL_Z[0], min(ROWS)) - 0.10
    z1 = max(PANEL_Z[1], max(ROWS)) + 0.10
    xml = os.path.join(a.out_dir, "_scene_wide.xml")
    dep.make_scene(dep.SCENE, xml, WALL_X, (y0, y1, z0, z1, a.ny, a.nz), site_pos='0 0.075 -0.0722')
    m = mujoco.MjModel.from_xml_path(xml)
    data = mujoco.MjData(m)
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "nozzle_site")
    tile_ids = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"dep_{j}_{i}")
                         for j in range(a.nz) for i in range(a.ny)])
    print(f"[wide] frames {len(t)} tiles {len(tile_ids)}")

    if a.view:
        print("[view] 打开 MuJoCo 窗口；拖拽旋转/滚轮缩放，关窗退出。")
        with mujoco.viewer.launch_passive(m, data) as viewer:
            viewer.cam.lookat[:] = [0.50, -0.25, 1.20]
            viewer.cam.distance = 2.8
            viewer.cam.azimuth = 35
            viewer.cam.elevation = -8
            Y, Z = make_grid(y0, y1, z0, z1, a.ny, a.nz)
            dose = np.zeros_like(Y)
            k0 = int(round(a.start / dt)); k1 = min(int(round((a.end if a.end > 0 else t[-1]) / dt)), len(t) - 1)
            t0 = time.time()
            cmap = dep.colormap()
            for k in range(k0, k1 + 1, a.stride):
                if not viewer.is_running():
                    break
                data.qpos[:] = qpos[k]
                mujoco.mj_forward(m, data)
                if a.on - 1e-9 <= t[k] <= a.off + 1e-9:
                    p = data.site_xpos[site]
                    R = data.site_xmat[site].reshape(3, 3)
                    ax = -R[:, 2]
                    if ax[0] > 0.1:
                        d = (WALL_X - p[0]) / ax[0]
                        if d > 0.05:
                            dose += footprint(Y, Z, p + ax * d, ax, d) * dt * a.stride
                vmax = max(float(np.percentile(dose, 99.5)), 1e-12)
                cols = cmap(np.clip(dose / vmax, 0, 1))
                m.geom_rgba[tile_ids, :3] = cols[..., :3].reshape(-1, 3)
                m.geom_rgba[tile_ids, 3] = 1.0
                viewer.user_scn.ngeom = 0
                p = data.site_xpos[site]
                R = data.site_xmat[site].reshape(3, 3)
                ax = -R[:, 2]
                if a.on - 1e-9 <= t[k] <= a.off + 1e-9:
                    dep.spray_geoms(viewer.user_scn, p, ax, WALL_X)
                viewer.sync()
                target = t0 + (k - k0) * dt / a.speed
                dts = target - time.time()
                if dts > 0:
                    time.sleep(dts)
        if a.view_hold > 0:
            t_end = time.time() + a.view_hold
            while viewer.is_running() and time.time() < t_end:
                viewer.sync()
                time.sleep(0.05)
        print("[view] closed")
        os._exit(0)

    if a.still:
        Y, Z = make_grid(y0, y1, z0, z1, a.ny, a.nz)
        dose = dose_loop(t, qpos, m, data, site, Y, Z, a.on, a.off, dt, tile_ids)
        k = int(round(a.still_t / dt))
        data.qpos[:] = qpos[k]; mujoco.mj_forward(m, data)
        r = mujoco.Renderer(m, 480, 640)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.50, -0.25, 1.20]
        cam.distance = 2.8; cam.azimuth = 35; cam.elevation = -8
        r.update_scene(data, camera=cam)
        from PIL import Image
        Image.fromarray(r.render()).save(os.path.join(a.out_dir, "still.png"))
        print("[still] saved")
        return

    if a.heatmap:
        ny, nz = 240, 220
        Y, Z = make_grid(y0, y1, z0, z1, ny, nz)
        dose = dose_loop(t, qpos, m, data, site, Y, Z, a.on, a.off, dt)
        yg = y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny
        zg = z0 + (np.arange(nz) + 0.5) * (z1 - z0) / nz
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        cmap = dep.colormap()
        vmax = float(np.percentile(dose, 99.5))
        fig, axs = plt.subplots(1, 3, figsize=(17, 6.4),
                                gridspec_kw={"width_ratios": [1.2, 0.55, 0.55]})
        ax = axs[0]
        im = ax.imshow(dose, origin="lower", extent=[y0, y1, z0, z1],
                       aspect="equal", cmap=cmap, vmin=0, vmax=vmax)
        ax.add_patch(Rectangle((PANEL_Y[0], PANEL_Z[0]), PANEL_Y[1] - PANEL_Y[0],
                               PANEL_Z[1] - PANEL_Z[0], fill=False, ec="w",
                               lw=1.3, ls="--"))
        for z in ROWS:
            ax.axhline(z, color="w", lw=0.4, alpha=0.45)
        ax.set_xlabel("y (m)"); ax.set_ylabel("z (m)")
        ax.set_title("oblique spray dose (wall x=%.2f, alpha>=60deg)" % WALL_X)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="relative dose")
        ax = axs[1]
        ic = int(np.argmin(np.abs(yg - (-0.25))))
        ax.plot(dose[:, ic] / vmax, zg, color="tab:blue")
        for z in ROWS:
            ax.axhline(z, color="k", lw=0.4, alpha=0.35)
        ax.set_xlabel("dose / p99.5"); ax.set_ylabel("z (m)")
        ax.set_title("vertical profile (y=-0.25)"); ax.grid(True, alpha=0.3)
        ax = axs[2]
        for i in (0, 2, 4, 6, 8):
            j = int(np.argmin(np.abs(zg - ROWS[i])))
            ax.plot(yg, dose[j] / vmax, lw=1.0, label=f"row{i} z={ROWS[i]:.2f}")
        ax.set_xlabel("y (m)"); ax.set_ylabel("dose / p99.5")
        ax.set_title("row-centre horizontal profiles"); ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        png = os.path.join(a.out_dir, "wide_deposition.png")
        fig.savefig(png, dpi=140)
        # metrics
        ym = (yg >= PANEL_Y[0]) & (yg <= PANEL_Y[1])
        zm = (zg >= PANEL_Z[0]) & (zg <= PANEL_Z[1])
        panel = dose[np.ix_(zm, ym)]
        cv = float(panel.std() / panel.mean())
        ym2 = (yg >= PANEL_Y[0] + 0.04) & (yg <= PANEL_Y[1] - 0.04)
        zm2 = (zg >= PANEL_Z[0] + 0.04) & (zg <= PANEL_Z[1] - 0.04)
        inner = dose[np.ix_(zm2, ym2)]
        cvi = float(inner.std() / inner.mean())
        rowstats = []
        for i, z in enumerate(ROWS):
            j = int(np.argmin(np.abs(zg - z)))
            mr = (yg >= -0.62 + 0.06) & (yg <= 0.12 - 0.06)
            v = dose[j, mr]
            rowstats.append(dict(row=i, z=float(z), mean=float(v.mean()),
                                 cv=float(v.std() / v.mean()),
                                 minmax=float((v.max() - v.min()) / v.mean())))
        rep = dict(wall_x=WALL_X, panel=dict(y=list(PANEL_Y), z=list(PANEL_Z),
                                             cv=cv, cv_inner=cvi),
                   rows=rowstats, rows_z=ROWS, on=a.on, off=a.off,
                   sigma_m=SIGMA, alpha_min_deg=60.0)
        json.dump(rep, open(os.path.join(a.out_dir, "wide_metrics.json"), "w"), indent=1)
        print("[heatmap]", png)
        print(f"[heatmap] panel CV {cv:.3f} inner CV {cvi:.3f}")
        for r in rowstats:
            print(f"  row{r['row']} z={r['z']:.3f} mean {r['mean']:.3f} cv {r['cv']:.3f} "
                  f"minmax {r['minmax']:.3f}")


if __name__ == "__main__":
    main()
