# -*- coding: utf-8 -*-
"""仿真回放 + 喷涂机启停信号可视化 (工艺测试看片用).

渲染 "原位M → 直线起点 → 恒速喷涂 → 直线终点 → 原位M" 全过程, 画面叠加:
- 喷涂机 ON/OFF 信号灯 + 事件提示 (信号源 = spray_timeline.json, 与实机
  播放器 SprayGate 同一份文件, 看到什么实机就发什么);
- 底部时间轴: 起步/喷涂/回位三段 + ON 区间 + 播放头 + ON/OFF 事件刻度;
- ON 时画喷雾锥(喷嘴→墙面落点)与落点光斑 (MuJoCo 自定义 geom, 不改场景文件).

两步(与 06/06b 同口径):
  <mujoco_py>  scripts/45_sim_spray_signal.py --plan <plan>            # 渲染帧
  <isaac_py>   scripts/45_sim_spray_signal.py --plan <plan> --assemble # mp4+总览图
"""
import argparse
import json
import os

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENE = os.path.join(BASE, "models/tiangong3_mjcf/tiangong3_airbrush_scene.xml")
FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
]


def font(sz):
    from PIL import ImageFont
    for f in FONT_CANDIDATES:
        if os.path.exists(f):
            try:
                return ImageFont.truetype(f, sz)
            except Exception:
                pass
    return ImageFont.load_default()


def render(a):
    import mujoco
    from PIL import Image, ImageDraw

    plan = os.path.abspath(a.plan)
    tj = np.load(os.path.join(plan, "trajectory.npz"), allow_pickle=True)
    meta = json.load(open(os.path.join(plan, "trajectory_meta.json"),
                          encoding="utf8"))
    tl = json.load(open(os.path.join(plan, "spray_timeline.json"),
                        encoding="utf8"))
    mo = np.load(os.path.join(plan, "ufo_motion", "view",
                              "wall_spray_motion.npz"))
    qpos = mo["qpos"].astype(float)
    base = meta.get("stations", {}).get("base", {"x": 0.0, "y": 0.0})
    qpos[:, 0] += float(base.get("x", 0.0))
    qpos[:, 1] += float(base.get("y", 0.0))
    t_wp = tj["t_wp"].astype(float)
    kind = tj["kind"].astype(str)
    wall_x = float(np.median(tj["wall_xyz"].astype(float)[:, 0]))
    u_lo, u_hi = tj["uniform_stroke_u"].astype(float)
    h_line = float(tj["row_heights"][0])
    fps = float(mo.get("fps", 30.0)) if "fps" in mo else 30.0
    T = len(qpos) / fps
    intervals = tl.get("intervals") or []
    events = tl.get("events") or []
    speed = tl.get("speed_mps", meta.get("single_line", {}).get("speed_mps", 0))

    m = mujoco.MjModel.from_xml_path(a.scene)
    # 墙移到规划墙距/带中心(只影响渲染, 不改动作/物理); 加高盖住行高
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "spray_wall")
    if gid >= 0:
        m.geom_pos[gid] = [wall_x, 0.5 * (u_lo + u_hi), 0.85]
        m.geom_size[gid] = [0.006, 0.5 * (u_hi - u_lo) + 0.25, 0.95]
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "nozzle_site")
    d = mujoco.MjData(m)
    W, H = a.width, a.height
    m.vis.global_.offwidth = W
    m.vis.global_.offheight = H
    r = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = a.az, a.el, a.dist
    cam.lookat[:] = [0.35, 0.5 * (u_lo + u_hi), 1.15]
    # 喷嘴跟踪特写: 喷雾锥/落点始终可见, ON/OFF 对比一目了然
    cam_close = mujoco.MjvCamera()
    cam_close.azimuth, cam_close.elevation, cam_close.distance = 100.0, 10.0, 0.55
    IW, IH = 320, 180
    r_close = mujoco.Renderer(m, IH, IW)
    ix0, iy0 = W - IW - 20, H - 250

    FR = os.path.join(plan, "sim_signal_frames")
    os.makedirs(FR, exist_ok=True)
    f_big, f_mid, f_small = font(26), font(20), font(16)
    bar_x0, bar_x1, bar_y = 70, W - 70, H - 34

    def sig_on(t):
        return any(t0 <= t <= t1 for t0, t1 in intervals)

    def phase(t):
        i = int(np.clip(np.searchsorted(t_wp, t), 0, len(kind) - 1))
        return kind[i]

    def capsule(sc, pa, pb, radius, rgba):
        # 不用 mjv_connector: 它不初始化 category 等字段(垃圾值→不渲染/段错误)
        dv = pb - pa
        L = float(np.linalg.norm(dv))
        if L < 1e-6:
            return
        z = dv / L
        tmp = np.array([0.0, 0.0, 1.0])
        if abs(z @ tmp) > 0.9:
            tmp = np.array([1.0, 0.0, 0.0])
        x = np.cross(tmp, z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        g = sc.geoms[sc.ngeom]
        mujoco.mjv_initGeom(
            g, mujoco.mjtGeom.mjGEOM_CAPSULE,
            np.array([radius, 0.5 * L, 0.0]), 0.5 * (pa + pb),
            np.column_stack([x, y, z]).flatten(), np.asarray(rgba, float))
        sc.ngeom += 1

    def add_spray(sc, p, ax):
        if ax[0] <= 0.1:
            return None
        hit = p + ax * ((wall_x - p[0]) / ax[0])
        for dy, dz in ((0.0, 0.0), (0.04, 0.02), (-0.04, -0.02),
                       (0.02, -0.04), (-0.02, 0.04)):
            capsule(sc, p, hit + np.array([0.0, dy, dz]), 0.014,
                    [0.15, 0.85, 1.0, 0.6])
        # 喷嘴激活光球 + 墙面落点光斑
        g = sc.geoms[sc.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([0.022, 0, 0]), p, np.eye(3).flatten(),
                            np.array([0.2, 1.0, 0.5, 0.95]))
        sc.ngeom += 1
        g = sc.geoms[sc.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([0.03, 0, 0]), hit, np.eye(3).flatten(),
                            np.array([1.0, 0.55, 0.05, 0.95]))
        sc.ngeom += 1
        return hit

    def overlay(img, t, on, ph):
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im, "RGBA")
        # 顶部信息 panel
        dr.rectangle([8, 8, 560, 86], fill=(0, 0, 0, 150))
        ph_txt = {"start": "① 起步: 原位 M → 直线起点",
                  "stroke": f"② 喷涂: 恒速 {speed:.3f} m/s",
                  "return": "③ 回位: 直线终点 → 原位 M"}.get(ph, ph)
        dr.text((20, 16), ph_txt, font=f_big, fill=(255, 255, 255))
        dr.text((20, 52), f"t = {t:5.2f}s / {T:.2f}s    直线 h={h_line:.2f}m  "
                f"u {u_lo:.2f}→{u_hi:.2f}m", font=f_small, fill=(200, 200, 200))
        # 右上信号灯
        lx = W - 250
        dr.rectangle([lx - 12, 8, W - 8, 86], fill=(0, 0, 0, 150))
        col = (0, 220, 120) if on else (90, 90, 90)
        dr.ellipse([lx, 18, lx + 34, 52], fill=col,
                   outline=(255, 255, 255), width=2)
        dr.text((lx + 44, 18), "喷涂机 ON" if on else "喷涂机 OFF",
                font=f_big, fill=(0, 255, 140) if on else (180, 180, 180))
        dr.text((lx + 44, 52), "Modbus reg13 bit1", font=f_small,
                fill=(160, 160, 160))
        # 事件闪示 (事件后 0.6s 内)
        for ev in events:
            dt = t - float(ev["t"])
            if 0 <= dt < 0.6:
                txt = ("▶ 发出开启信号 ON" if ev["state"] == 1
                       else "■ 发出关闭信号 OFF")
                c = (0, 255, 140) if ev["state"] == 1 else (255, 120, 90)
                dr.rectangle([W // 2 - 170, H - 96, W // 2 + 170, H - 58],
                             fill=(0, 0, 0, 180))
                dr.text((W // 2 - 150, H - 92), txt, font=f_big, fill=c)
        # 底部时间轴
        dr.rectangle([bar_x0 - 8, bar_y - 22, bar_x1 + 8, bar_y + 22],
                     fill=(0, 0, 0, 150))

        def tx(tt):
            return bar_x0 + (bar_x1 - bar_x0) * tt / T
        t_st0 = float(t_wp[np.argmax(kind == "stroke")])
        t_st1 = float(t_wp[len(kind) - 1 - np.argmax(kind[::-1] == "stroke")])
        dr.rectangle([tx(0), bar_y - 5, tx(t_st0), bar_y + 5],
                     fill=(120, 120, 120))
        dr.rectangle([tx(t_st0), bar_y - 5, tx(t_st1), bar_y + 5],
                     fill=(70, 130, 220))
        dr.rectangle([tx(t_st1), bar_y - 5, tx(T), bar_y + 5],
                     fill=(120, 120, 120))
        for t0, t1 in intervals:
            dr.rectangle([tx(t0), bar_y - 8, tx(t1), bar_y + 8],
                         fill=(0, 200, 110))
        for ev in events:
            xe = tx(float(ev["t"]))
            c = (0, 255, 140) if ev["state"] == 1 else (255, 120, 90)
            dr.line([xe, bar_y - 14, xe, bar_y + 14], fill=c, width=2)
            dr.text((xe - 24, bar_y - 34),
                    f"{'ON' if ev['state'] == 1 else 'OFF'} {ev['t']:.2f}s",
                    font=f_small, fill=c)
        xp = tx(t)
        dr.line([xp, bar_y - 16, xp, bar_y + 16], fill=(255, 255, 255), width=2)
        dr.text((bar_x0 - 40, bar_y - 8), "0s", font=f_small,
                fill=(200, 200, 200))
        dr.text((bar_x1 + 12, bar_y - 8), f"{T:.1f}s", font=f_small,
                fill=(200, 200, 200))
        return np.asarray(im)

    n_on = 0
    for k in range(0, len(qpos), a.every):
        t = k / fps
        on = sig_on(t)
        n_on += int(on)
        d.qpos[:] = qpos[k]
        mujoco.mj_forward(m, d)
        p = d.site_xpos[sid].copy()
        ax = -d.site_xmat[sid].reshape(3, 3)[:, 2]
        r.update_scene(d, camera=cam)
        hit = add_spray(r.scene, p, ax) if on else None
        img = r.render()
        # 特写: 相机盯住喷嘴-墙间隙中点
        cam_close.lookat[:] = (p + hit) * 0.5 if hit is not None else p + ax * 0.2
        r_close.update_scene(d, camera=cam_close)
        if on:
            add_spray(r_close.scene, p, ax)
        im = Image.fromarray(img)
        im.paste(Image.fromarray(r_close.render()), (ix0, iy0))
        dr = ImageDraw.Draw(im, "RGBA")
        dr.rectangle([ix0 - 2, iy0 - 2, ix0 + IW + 2, iy0 + IH + 2],
                     outline=(255, 255, 255, 220), width=2)
        dr.text((ix0, iy0 - 24), "喷嘴特写 · 喷雾锥=ON", font=f_small,
                fill=(255, 255, 255))
        img = overlay(np.asarray(im), t, on, phase(t))
        Image.fromarray(img).save(os.path.join(FR, f"f_{k:05d}.png"))
        if (k // a.every) % 100 == 0:
            print(f"[45] {k}/{len(qpos)} 帧 (t={t:.2f}s, "
                  f"{'ON' if on else 'OFF'})", flush=True)
    r.close()
    r_close.close()

    # ---- 信号核对 (与实机 SprayGate 同源) ----
    t_st0 = float(t_wp[np.argmax(kind == "stroke")])
    t_st1 = float(t_wp[len(kind) - 1 - np.argmax(kind[::-1] == "stroke")])
    print(f"[45] 信号核对: stroke 窗口 [{t_st0:.2f}, {t_st1:.2f}]s")
    for ev in events:
        inside = t_st0 - 0.1 <= float(ev["t"]) <= t_st1 + 0.1
        print(f"[45]   {'ON ' if ev['state'] == 1 else 'OFF'} t={ev['t']:.2f}s "
              f"{'在走线窗口内 ✓' if inside else '⚠ 不在走线窗口'}")
    print(f"[45] ON 帧 {n_on}/{len(range(0, len(qpos), a.every))} "
          f"(≈{n_on / fps:.2f}s)")
    print(f"[45] 帧目录 {FR}")
    print(f"[45] 合成: <isaac_py> scripts/45_sim_spray_signal.py "
          f"--plan {a.plan} --assemble")


def assemble(a):
    import glob
    import imageio
    from PIL import Image, ImageDraw

    plan = os.path.abspath(a.plan)
    FR = os.path.join(plan, "sim_signal_frames")
    frames = sorted(glob.glob(os.path.join(FR, "f_*.png")))
    if not frames:
        raise SystemExit("[45] 无帧, 先用 mujoco 环境渲染")
    fps = a.fps
    imgs = [np.asarray(Image.open(p)) for p in frames]
    mp4 = os.path.join(plan, "sim_spray_signal.mp4")
    imageio.mimwrite(mp4, imgs, fps=fps, quality=8, macro_block_size=8)
    print(f"[45] mp4: {mp4}  {len(imgs)}帧 @{fps}fps "
          f"({len(imgs) / fps:.1f}s)")
    # 总览图: 8 关键帧 4x2
    tl = json.load(open(os.path.join(plan, "spray_timeline.json"),
                        encoding="utf8"))
    T = tl["duration_s"]
    t_on = tl["events"][0]["t"]
    t_off = tl["events"][1]["t"]
    keys = [0.0, t_on - 0.3, t_on + 0.3, 0.33 * T, 0.55 * T,
            t_off - 0.3, t_off + 0.5, T - 0.05]
    caps = ["原位 M (首帧)", "到达起点·即将开枪", "开枪 ON",
            "喷涂中段", "喷涂中段", "即将关枪", "关枪 OFF·回位", "回到原位 M (末帧)"]
    idx = [min(int(round(tt * fps)), len(imgs) - 1) for tt in keys]
    tw, th = imgs[0].shape[1] // 2, imgs[0].shape[0] // 2
    sheet = Image.new("RGB", (4 * tw + 30, 2 * (th + 26) + 10), "white")
    dr = ImageDraw.Draw(sheet)
    fnt = font(15)
    for j, (i, cap) in enumerate(zip(idx, caps)):
        rr, cc = divmod(j, 4)
        x, y = 6 + cc * (tw + 6), 6 + rr * (th + 26)
        sheet.paste(Image.fromarray(imgs[i]).resize((tw, th)), (x, y))
        dr.text((x + 2, y + th + 4), f"{keys[j]:.2f}s {cap}", font=fnt,
                fill="black")
    sheet_p = os.path.join(plan, "fig_spray_signal_sheet.png")
    sheet.save(sheet_p)
    print(f"[45] 总览图: {sheet_p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default=os.path.join(
        BASE, "station/t3_plans/plan_20261111_line08"))
    ap.add_argument("--scene", default=SCENE)
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--az", type=float, default=95.0)
    ap.add_argument("--el", type=float, default=15.0)
    ap.add_argument("--dist", type=float, default=3.2)
    a = ap.parse_args()
    if a.assemble:
        assemble(a)
    else:
        render(a)


if __name__ == "__main__":
    main()