# -*- coding: utf-8 -*-
"""MuJoCo replay of the rebuilt base100 trajectory + accumulated deposition.

- Builds qpos38 from the deploy CSV (waist+arm) and the leg IK (stand height).
- Moves the scene wall to x=1.0 and adds a tile grid on it; tile colours show
  the accumulated spray dose (D95 radius 0.111 m, Gaussian).
- --view: opens the interactive MuJoCo viewer, plays 0..90 s.
- --record: renders a video of the spray window with the deposition.
- --heatmap: saves a deposition heatmap + profiles PNG and prints uniformity.

Usage:
  python 40_mujoco_deposition.py --csv <deploy>/tiangong3_joint_trajectory_10.csv \
      --out-dir out/mujoco_dep --view
"""
import argparse
import json
import os
import subprocess
import time

import numpy as np
import mujoco
import mujoco.viewer

import tiangong3_kinematics as T3

COLS = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
        "shoulder_pitch_r_joint", "shoulder_roll_r_joint", "shoulder_yaw_r_joint",
        "elbow_pitch_r_joint", "elbow_yaw_r_joint", "wrist_pitch_r_joint",
        "wrist_roll_r_joint"]
SCENE = os.environ.get(
    "T3_SCENE",
    os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  os.pardir, "models", "mjcf",
                                  "tiangong3_airbrush_scene_gun90.xml")))
TOOL = np.array([0.0, -0.075, -0.14])
SIGMA = 0.111 / 2.4477          # D95 radius 0.111 m -> Gaussian sigma
D0 = 0.43


def load_qpos(csv):
    d = np.genfromtxt(csv, delimiter=",", names=True)
    q = np.column_stack([d[c] for c in COLS])
    pz = d["stand_height_target_m"]
    t = d["time_s"]
    leg = T3.leg_ik(pz)
    qleg = leg["q"]
    q6 = np.zeros((len(pz), 6))
    q6[:, 0] = qleg[:, 0]; q6[:, 1] = qleg[:, 1]
    q6[:, 3] = qleg[:, 2]; q6[:, 4] = qleg[:, 3]
    h = T3.leg_pelvis_h_fk(q6)
    qpos = np.zeros((len(pz), 38))
    qpos[:, 2] = h
    qpos[:, 3] = 1.0
    for off in (7, 13):
        qpos[:, off] = qleg[:, 0]
        qpos[:, off + 1] = qleg[:, 1] if off == 13 else -qleg[:, 1]
        qpos[:, off + 3] = qleg[:, 2]
        qpos[:, off + 4] = qleg[:, 3]
    qpos[:, 19:22] = q[:, 0:3]
    qpos[:, 24:31] = np.array([0.10, 0.40, -0.05, -0.60, 0, 0, 0])
    qpos[:, 31:38] = q[:, 3:10]
    return t, qpos, q, pz


def make_scene(scene, out_xml, wall_x, grid, site_pos=None):
    y0, y1, z0, z1, ny, nz = grid
    s = open(scene, encoding="utf-8").read()
    s = s.replace('pos="0.90 0 0.85"', f'pos="{wall_x:.4f} 0 0.85"')
    s = s.replace('rgba="0.22 0.48 0.92 0.30"', 'rgba="0.88 0.89 0.90 1"')
    if site_pos is not None:
        s = s.replace('pos="-0.075 0 -0.0722"', f'pos="{site_pos}"')
    meshdir = os.path.join(os.path.dirname(scene), "meshes") + "/"
    s = s.replace('meshdir="meshes/"', f'meshdir="{meshdir}"')
    dy = (y1 - y0) / ny
    dz = (z1 - z0) / nz
    tiles = []
    for j in range(nz):
        z = z0 + (j + 0.5) * dz
        for i in range(ny):
            y = y0 + (i + 0.5) * dy
            tiles.append(
                f'<geom name="dep_{j}_{i}" type="box" pos="0.9930 {y:.5f} {z:.5f}" '
                f'size="0.0006 {0.46*dy:.5f} {0.46*dz:.5f}" '
                f'rgba="0.90 0.91 0.92 1" contype="0" conaffinity="0"/>')
    s = s.replace("</worldbody>", "\n".join(tiles) + "\n  </worldbody>")
    with open(out_xml, "w", encoding="utf-8") as f:
        f.write(s)
    return dy, dz


def colormap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("paint", [
        (0.00, (0.90, 0.91, 0.92)),
        (0.10, (0.62, 0.80, 1.00)),
        (0.35, (0.15, 0.45, 0.95)),
        (0.60, (0.05, 0.72, 0.35)),
        (0.82, (1.00, 0.78, 0.10)),
        (1.00, (0.90, 0.08, 0.04)),
    ])


def deposition(t, qpos, m, data, site_id, wall_x, Y, Z, on, off, dt,
               tile_ids=None, dose=None):
    """Accumulate dose on the Y,Z grid; optionally update tile colours."""
    cmap = colormap()
    if dose is None:
        dose = np.zeros_like(Y)
    for k in range(len(t)):
        data.qpos[:] = qpos[k]
        mujoco.mj_forward(m, data)
        if on - 1e-9 <= t[k] <= off + 1e-9:
            p = data.site_xpos[site_id]
            R = data.site_xmat[site_id].reshape(3, 3)
            a = -R[:, 2]
            if a[0] > 0.2:
                d = (wall_x - p[0]) / a[0]
                if d > 0.05:
                    c = p + a * d
                    w = np.exp(-((Y - c[1]) ** 2 + (Z - c[2]) ** 2) / (2 * SIGMA ** 2))
                    dose += w * dt * (D0 / d) ** 2
        if tile_ids is not None:
            vmax = max(float(np.percentile(dose, 99.5)), 1e-12)
            cols = cmap(np.clip(dose / vmax, 0, 1))
            m.geom_rgba[tile_ids, :3] = cols[..., :3].reshape(-1, 3)
            m.geom_rgba[tile_ids, 3] = 1.0
    return dose


def spray_geoms(sc, p, ax, wall_x):
    if ax[0] <= 0.1:
        return None
    hit = p + ax * ((wall_x - p[0]) / ax[0])
    for dy, dz in ((0.0, 0.0), (0.04, 0.02), (-0.04, -0.02),
                   (0.02, -0.04), (-0.02, 0.04)):
        pa = np.asarray(p, float)
        pb = hit + np.array([0.0, dy, dz])
        dv = pb - pa
        L = float(np.linalg.norm(dv))
        if L < 1e-6:
            continue
        z = dv / L
        tmp = np.array([0.0, 0.0, 1.0])
        if abs(z @ tmp) > 0.9:
            tmp = np.array([1.0, 0.0, 0.0])
        x = np.cross(tmp, z); x /= np.linalg.norm(x)
        y = np.cross(z, x)
        g = sc.geoms[sc.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE,
                            np.array([0.012, 0.5 * L, 0.0]), 0.5 * (pa + pb),
                            np.column_stack([x, y, z]).flatten(),
                            np.array([0.15, 0.85, 1.0, 0.55]))
        sc.ngeom += 1
    g = sc.geoms[sc.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([0.022, 0, 0]), np.asarray(p, float),
                        np.eye(3).flatten(), np.array([0.2, 1.0, 0.5, 0.95]))
    sc.ngeom += 1
    g = sc.geoms[sc.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([0.028, 0, 0]), hit,
                        np.eye(3).flatten(), np.array([1.0, 0.55, 0.05, 0.95]))
    sc.ngeom += 1
    return hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--scene", default=SCENE)
    ap.add_argument("--wall-x", type=float, default=1.0)
    ap.add_argument("--on", type=float, default=7.7)
    ap.add_argument("--off", type=float, default=77.7)
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--heatmap", action="store_true")
    ap.add_argument("--speed", type=float, default=1.5)
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=90.0)
    ap.add_argument("--ny", type=int, default=40)
    ap.add_argument("--nz", type=int, default=38)
    ap.add_argument("--stride", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    t, qpos, q, pz = load_qpos(a.csv)
    dt = float(np.median(np.diff(t)))
    y0, y1, z0, z1 = -0.65, 0.05, 0.84, 1.52
    grid = (y0, y1, z0, z1, a.ny, a.nz)
    dy, dz = (y1 - y0) / a.ny, (z1 - z0) / a.nz
    Y = (y0 + (np.arange(a.ny) + 0.5) * dy)[None, :] * np.ones((a.nz, 1))
    Z = (z0 + (np.arange(a.nz) + 0.5) * dz)[:, None] * np.ones((1, a.ny))
    xml = os.path.join(a.out_dir, "_scene_deposition.xml")
    make_scene(a.scene, xml, a.wall_x, grid)
    m = mujoco.MjModel.from_xml_path(xml)
    data = mujoco.MjData(m)
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "nozzle_site")
    tile_ids = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"dep_{j}_{i}")
                         for j in range(a.nz) for i in range(a.ny)])
    print(f"[dep] model nq={m.nq} geoms={m.ngeom} tiles={len(tile_ids)} "
          f"sigma={SIGMA*1000:.1f}mm wall_x={a.wall_x}")

    if a.view:
        print("[view] 打开 MuJoCo 窗口；拖拽旋转/滚轮缩放，关窗退出。")
        with mujoco.viewer.launch_passive(m, data) as viewer:
            viewer.cam.lookat[:] = [0.50, -0.30, 1.10]
            viewer.cam.distance = 2.1
            viewer.cam.azimuth = 35
            viewer.cam.elevation = -10
            dose = np.zeros_like(Y)
            k0 = int(round(a.start / dt))
            k1 = min(int(round(a.end / dt)), len(t) - 1)
            t0 = time.time()
            for k in range(k0, k1 + 1, a.stride):
                if not viewer.is_running():
                    break
                data.qpos[:] = qpos[k]
                mujoco.mj_forward(m, data)
                if a.on - 1e-9 <= t[k] <= a.off + 1e-9:
                    p = data.site_xpos[site]
                    R = data.site_xmat[site].reshape(3, 3)
                    ax = -R[:, 2]
                    if ax[0] > 0.2:
                        d = (a.wall_x - p[0]) / ax[0]
                        if d > 0.05:
                            c = p + ax * d
                            w = np.exp(-((Y - c[1]) ** 2 + (Z - c[2]) ** 2) /
                                       (2 * SIGMA ** 2))
                            dose += w * (dt * a.stride) * (D0 / d) ** 2
                vmax = max(float(np.percentile(dose, 99.5)), 1e-12)
                cols = colormap()(np.clip(dose / vmax, 0, 1))
                m.geom_rgba[tile_ids, :3] = cols[..., :3].reshape(-1, 3)
                m.geom_rgba[tile_ids, 3] = 1.0
                viewer.user_scn.ngeom = 0
                p = data.site_xpos[site]
                R = data.site_xmat[site].reshape(3, 3)
                ax = -R[:, 2]
                if a.on - 1e-9 <= t[k] <= a.off + 1e-9:
                    spray_geoms(viewer.user_scn, p, ax, a.wall_x)
                viewer.sync()
                target = t0 + (k - k0) * dt / a.speed
                dts = target - time.time()
                if dts > 0:
                    time.sleep(dts)
        print("[view] closed")
        os._exit(0)

    # ---- offscreen: deposit + optional record / heatmap ----
    frames_dir = os.path.join(a.out_dir, "frames")
    if a.record:
        os.makedirs(frames_dir, exist_ok=True)
        renderer = mujoco.Renderer(m, 540, 860)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.50, -0.30, 1.10]
        cam.distance = 2.1
        cam.azimuth = 35
        cam.elevation = -10
        from PIL import Image, ImageDraw
        nstep = max(1, int(round((1.0 / a.fps) / dt)))
        k0 = int(round(a.start / dt)); k1 = min(int(round(a.end / dt)), len(t) - 1)
        dose = np.zeros_like(Y)
        idx = 0
        for k in range(k0, k1 + 1):
            data.qpos[:] = qpos[k]
            mujoco.mj_forward(m, data)
            if a.on - 1e-9 <= t[k] <= a.off + 1e-9:
                p = data.site_xpos[site]
                R = data.site_xmat[site].reshape(3, 3)
                ax = -R[:, 2]
                if ax[0] > 0.2:
                    d = (a.wall_x - p[0]) / ax[0]
                    if d > 0.05:
                        c = p + ax * d
                        w = np.exp(-((Y - c[1]) ** 2 + (Z - c[2]) ** 2) /
                                   (2 * SIGMA ** 2))
                        dose += w * dt * (D0 / d) ** 2
            if k % nstep:
                continue
            vmax = max(float(np.percentile(dose, 99.5)), 1e-12)
            cols = colormap()(np.clip(dose / vmax, 0, 1))
            m.geom_rgba[tile_ids, :3] = cols[..., :3].reshape(-1, 3)
            m.geom_rgba[tile_ids, 3] = 1.0
            renderer.update_scene(data, camera=cam)
            img = renderer.render()
            im = Image.fromarray(img)
            dr = ImageDraw.Draw(im, "RGBA")
            on = a.on - 1e-9 <= t[k] <= a.off + 1e-9
            txt = (f"t={t[k]:5.1f}s  {'SPRAY ON' if on else 'spray off'}  "
                   f"row={int(np.clip(np.searchsorted([7.7+9.1429*i for i in range(8)], t[k]),1,7))}")
            dr.rectangle([0, 0, 330, 26], fill=(0, 0, 0, 150))
            dr.text((8, 6), txt, fill=(255, 255, 255, 255))
            im.save(os.path.join(frames_dir, f"{idx:05d}.png"))
            idx += 1
        print(f"[record] {idx} frames -> {frames_dir}")
        mp4 = os.path.join(a.out_dir, "mujoco_deposition.mp4")
        try:
            subprocess.run(["ffmpeg", "-y", "-framerate", str(a.fps),
                            "-i", os.path.join(frames_dir, "%05d.png"),
                            "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-crf", "20", mp4], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print("[record] mp4:", mp4)
        except Exception as exc:  # noqa: BLE001
            print("[record] ffmpeg failed:", exc)
        return

    # ---- fine heatmap ----
    if a.heatmap:
        ny, nz = 220, 210
        Yf = (y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny)[None, :] * np.ones((nz, 1))
        Zf = (z0 + (np.arange(nz) + 0.5) * (z1 - z0) / nz)[:, None] * np.ones((1, ny))
        dose = deposition(t, qpos, m, data, site, a.wall_x, Yf, Zf, a.on, a.off, dt)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        cmap = colormap()
        vmax = float(np.percentile(dose, 99.5))
        fig, axs = plt.subplots(1, 3, figsize=(16, 6.2),
                                gridspec_kw={"width_ratios": [1.15, 0.55, 0.55]})
        ax = axs[0]
        im = ax.imshow(dose, origin="lower", extent=[y0, y1, z0, z1],
                       aspect="equal", cmap=cmap, vmin=0, vmax=vmax)
        ax.set_xlabel("y (m)"); ax.set_ylabel("z (m)")
        ax.set_title("accumulated spray dose (wall x=%.2f m)" % a.wall_x)
        yc, zc = -0.315, 1.1775
        ax.add_patch(Rectangle((yc - 0.2825, zc - 0.30), 0.565, 0.60,
                               fill=False, ec="w", lw=1.2, ls="--"))
        for i in range(7):
            z = 1.385 - (1.385 - 0.970) / 6 * i
            ax.axhline(z, color="w", lw=0.4, alpha=0.5)
        ax.plot([-0.49, -0.14], [1.385, 1.385], "c-", lw=1.0, alpha=0.8)
        ax.plot([-0.49, -0.14], [0.970, 0.970], "c-", lw=1.0, alpha=0.8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="relative dose")
        # vertical profile at panel centre
        jc = np.argmin(np.abs((z0 + (np.arange(nz) + 0.5) * (z1 - z0) / nz) - zc))
        ic = np.argmin(np.abs((y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny) - yc))
        ax = axs[1]
        zgrid = z0 + (np.arange(nz) + 0.5) * (z1 - z0) / nz
        ax.plot(dose[:, ic] / vmax, zgrid, "-", color="tab:blue")
        for i in range(7):
            ax.axhline(1.385 - (1.385 - 0.970) / 6 * i, color="k", lw=0.4, alpha=0.4)
        ax.set_xlabel("dose / p99.5"); ax.set_ylabel("z (m)")
        ax.set_title("vertical profile (y=%.2f)" % yc); ax.grid(True, alpha=0.3)
        ax = axs[2]
        ygrid = y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny
        for i in (0, 2, 4, 6):
            z = 1.385 - (1.385 - 0.970) / 6 * i
            j = np.argmin(np.abs(zgrid - z))
            ax.plot(ygrid, dose[j] / vmax, lw=1.0, label=f"row{i} z={z:.3f}")
        ax.set_xlabel("y (m)"); ax.set_ylabel("dose / p99.5")
        ax.set_title("row-centre horizontal profiles"); ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        png = os.path.join(a.out_dir, "deposition_heatmap.png")
        fig.savefig(png, dpi=140)
        # metrics on the panel
        ymask = (ygrid >= yc - 0.2825) & (ygrid <= yc + 0.2825)
        zmask = (zgrid >= zc - 0.30) & (zgrid <= zc + 0.30)
        panel = dose[np.ix_(zmask, ymask)]
        cv = float(panel.std() / panel.mean())
        yc_in = (ygrid >= yc - 0.2825 + 0.04) & (ygrid <= yc + 0.2825 - 0.04)
        zc_in = (zgrid >= zc - 0.30 + 0.04) & (zgrid <= zc + 0.30 - 0.04)
        inner = dose[np.ix_(zc_in, yc_in)]
        cvi = float(inner.std() / inner.mean())
        # row-centre uniformity on the 6 cm inset of the swept width
        rowstats = []
        for i in range(7):
            z = 1.385 - (1.385 - 0.970) / 6 * i
            j = np.argmin(np.abs(zgrid - z))
            mrow = (ygrid >= -0.49 + 0.06) & (ygrid <= -0.14 - 0.06)
            v = dose[j, mrow]
            rowstats.append(dict(row=i, z=float(z), mean=float(v.mean()),
                                 cv=float(v.std() / v.mean()),
                                 minmax=float((v.max() - v.min()) / v.mean())))
        rep = dict(wall_x=a.wall_x, on=a.on, off=a.off, sigma_m=SIGMA,
                   panel=dict(y=[yc - 0.2825, yc + 0.2825],
                              z=[zc - 0.30, zc + 0.30], cv=cv, cv_inner=cvi),
                   rows=rowstats)
        with open(os.path.join(a.out_dir, "deposition_metrics.json"), "w") as f:
            json.dump(rep, f, indent=1)
        print(f"[heatmap] {png}")
        print(f"[heatmap] panel CV {cv:.3f}  inner CV {cvi:.3f}")
        for r in rowstats:
            print(f"  row{r['row']} z={r['z']:.3f}  cv {r['cv']:.3f}  "
                  f"(max-min)/mean {r['minmax']:.3f}")


if __name__ == "__main__":
    main()
