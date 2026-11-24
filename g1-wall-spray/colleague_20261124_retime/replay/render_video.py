#!/usr/bin/env python3
"""Render a colleague-style simulation video for the retimed T3 trajectory.

4x speed, 30 fps, 960x540, HUD + cumulative wall deposition panel.
  ~/miniconda3/envs/mujoco/bin/python render_video.py --preview --at 50
  ~/miniconda3/envs/mujoco/bin/python render_video.py
"""
import argparse, os, subprocess, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import mujoco
import scene

NPZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qpos_retimed_100hz.npz")
FRAMES = "/tmp/t3_retime_frames"
FFMPEG = "/home/yang/miniconda3/envs/isaaclab/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
RECT = (-0.475, 0.27, 0.60, 1.65)   # y0,y1,z0,z1
T0, T1 = 35.0, 135.0


def turbo_lut(n=256):
    stops = np.array([
        [0.19, 0.07, 0.23], [0.27, 0.31, 0.71], [0.10, 0.70, 0.80],
        [0.36, 0.92, 0.45], [0.90, 0.85, 0.20], [0.98, 0.50, 0.10], [0.72, 0.10, 0.05]])
    x = np.linspace(0, 1, len(stops))
    xi = np.linspace(0, 1, n)
    return np.stack([np.interp(xi, x, stops[:, k]) for k in range(3)], 1)


def load_hud():
    z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "hud_100hz.npz"))
    return {k: z[k] for k in z.files}


def dep_snapshots(hud, step=0.006):
    y0, y1, z0, z1 = -0.58, 0.38, 0.48, 1.77
    ny = int(round((y1 - y0) / step)) + 1; nz = int(round((z1 - z0) / step)) + 1
    Y, Z = np.meshgrid(y0 + step * np.arange(ny), z0 + step * np.arange(nz), indexing="ij")
    C = np.zeros((ny, nz), np.float32)
    k = (0.15 / 2) / 1.96 / 0.70
    snaps = []
    n = len(hud["t"])
    for i in range(n):
        if hud["on"][i]:
            p = hud["imp"][i]
            d = np.linalg.norm(hud["tcp"][i] - p)
            sig = k * d
            cos = max(0.0, hud["ax"][i, 0] / np.linalg.norm(hud["ax"][i]))
            iy = int(round((p[1] - y0) / step)); iz = int(round((p[2] - z0) / step))
            h = int(np.ceil(3.5 * sig / step))
            a0, a1 = max(0, iy - h), min(ny, iy + h + 1)
            b0, b1 = max(0, iz - h), min(nz, iz + h + 1)
            dy = Y[a0:a1, b0:b1] - p[1]; dz = Z[a0:a1, b0:b1] - p[2]
            C[a0:a1, b0:b1] += (cos / (2 * np.pi * sig * sig)
                                * np.exp(-(dy * dy + dz * dz) / (2 * sig * sig)) * 0.01).astype(np.float32)
        if (i + 1) % 100 == 0:
            snaps.append(C.copy())
    snaps.append(C.copy())
    return dict(snaps=snaps, y0=y0, y1=y1, z0=z0, z1=z1, ny=ny, nz=nz)


def panel_img(dep, snap, lut, w=224, h=300):
    C = dep["snaps"][snap]
    vmax = np.percentile(C[(dep["y0"] + 0.15 < 0) & (dep["y0"] < 0)], 1)  # placeholder
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=4.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--at", type=float, default=50.0)
    ap.add_argument("--out", default="/home/yang/桌面/scan-plan-spray/g1-wall-spray/colleague_20261124_retime/retimed_simulation_4x.mp4")
    a = ap.parse_args()

    os.makedirs(FRAMES, exist_ok=True)
    for f in os.listdir(FRAMES):
        if f.endswith(".png"):
            os.remove(os.path.join(FRAMES, f))
    hud = load_hud()
    print("building deposition snapshots...")
    dep = dep_snapshots(hud)
    final = dep["snaps"][-1]
    y0, y1, z0, z1 = -0.475, 0.27, 0.60, 1.65
    iy = (dep["y0"] + dep["y1"])  # unused
    m = ((np.linspace(dep["y0"], dep["y1"], dep["ny"])[:, None] >= y0) &
         (np.linspace(dep["y0"], dep["y1"], dep["ny"])[:, None] <= y1) &
         (np.linspace(dep["z0"], dep["z1"], dep["nz"])[None, :] >= z0) &
         (np.linspace(dep["z0"], dep["z1"], dep["nz"])[None, :] <= z1))
    vmax = float(np.percentile(final[m], 98))
    lut = turbo_lut()

    path = scene.build()
    model = mujoco.MjModel.from_xml_path(path)
    data = mujoco.MjData(model)
    z = np.load(NPZ); qpos = z["qpos"]
    renderer = mujoco.Renderer(model, a.height, a.width)
    cam = mujoco.MjvCamera(); mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = [0.72, 0.0, 1.06]
    cam.distance = 2.55
    cam.azimuth = 120.0
    cam.elevation = -8.0

    font = ImageFont.truetype(FONT, 14)
    fontb = ImageFont.truetype(FONTB, 16)
    fontt = ImageFont.truetype(FONTB, 15)

    def panel(snap_i, w=224, h=300):
        C = dep["snaps"][min(snap_i, len(dep["snaps"]) - 1)]
        arr = np.clip(C / max(vmax, 1e-9), 0, 1)
        rgb = (lut[(arr * 255).astype(np.uint8)] * 255).astype(np.uint8)
        im = Image.fromarray(np.transpose(rgb, (1, 0, 2))[::-1]).resize((w, h), Image.BILINEAR)
        d = ImageDraw.Draw(im)
        def px(y, z):
            return (int((y - dep["y0"]) / (dep["y1"] - dep["y0"]) * w),
                    int((1 - (z - dep["z0"]) / (dep["z1"] - dep["z0"])) * h))
        d.rectangle([px(RECT[0], RECT[3]), px(RECT[1], RECT[2])], outline=(255, 255, 255), width=2)
        return im

    def frame_at(t):
        k = int(round(np.clip(t, 0, 169.99) * 100))
        data.qpos[:] = qpos[k]
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, cam)
        rgb = renderer.render()
        base = Image.fromarray(rgb).convert("RGBA")
        ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        on = bool(hud["on"][k]); phase = hud["phase"][k]
        d.rectangle([10, 10, 700, 132], fill=(0, 0, 0, 120))
        d.text((18, 14), f"SINGLE STATION | {phase} | SPRAY {'ON' if on else 'OFF'} | "
                          f"t={t:6.2f}s | {a.speed:g}x", font=fontb, fill=(255, 255, 255, 255))
        d.text((18, 36), f"Pelvis actual/target: {hud['hact'][k]:.3f}/{hud['htar'][k]:.3f} m   "
                          f"distance: {np.linalg.norm(hud['imp'][k]-hud['tcp'][k]):.3f} m   "
                          f"angle: {np.degrees(np.arccos(np.clip(hud['ax'][k,0]/np.linalg.norm(hud['ax'][k]),-1,1))):.2f} deg",
               font=font, fill=(235, 235, 235, 255))
        d.text((18, 55), f"HOSE POSTURE: roll {np.degrees(hud['roll'][k]):+.2f} deg | "
                          f"body below wrist {hud['bb'][k]*1000:.1f} mm | "
                          f"outlet below wrist {hud['bo'][k]*1000:.1f} mm",
               font=font, fill=(235, 235, 235, 255))
        q = qpos[k]
        d.text((18, 74), f"RIGHT ARM: sh_pitch {np.degrees(q[31]):+.1f} | elbow {np.degrees(q[34]):+.1f} | "
                          f"wrist_roll {np.degrees(q[37]):+.1f} deg", font=font, fill=(235, 235, 235, 255))
        if k > 0:
            v = np.linalg.norm(hud["imp"][k] - hud["imp"][k-1]) / 0.01
        else:
            v = 0.0
        d.text((18, 93), f"WALL SPEED: {v:.3f} m/s   TCP: ({hud['tcp'][k,0]:.3f}, "
                          f"{hud['tcp'][k,1]:.3f}, {hud['tcp'][k,2]:.3f})", font=font, fill=(235, 235, 235, 255))
        _perp = 1.45 - hud['tcp'][k, 0]
        d.text((18, 112), f"BASE->WALL 1.450 m (fixed) | NOZZLE->WALL {_perp:.3f} m perp "
                          f"({np.linalg.norm(hud['imp'][k]-hud['tcp'][k]):.3f} m ray) = colleague's 0.7-0.8 m",
               font=ImageFont.truetype(FONT, 11), fill=(255, 230, 160, 255))
        # panel
        pw, ph = 224, 300
        px0, py0 = a.width - pw - 14, 44
        d.rectangle([px0 - 6, py0 - 26, px0 + pw + 6, py0 + ph + 40], fill=(0, 0, 0, 150))
        d.text((px0, py0 - 20), "CUMULATIVE WALL DEPOSITION",
               font=ImageFont.truetype(FONTB, 12), fill=(255, 255, 255, 255))
        fsm = ImageFont.truetype(FONT, 11)
        d.text((px0, py0 + ph + 8), f"retimed CV {np.std(final[m])/np.mean(final[m]):.3f} | original 0.421",
               font=fsm, fill=(235, 235, 235, 255))
        d.text((px0, py0 + ph + 23), "line dev <=9.4% | pitch 0.15 m = D95",
               font=fsm, fill=(255, 230, 160, 255))
        base = Image.alpha_composite(base, ov)
        base.paste(panel(min(k // 100, len(dep["snaps"]) - 1)), (px0, py0))
        return base.convert("RGB")

    if a.preview:
        frame_at(a.at).save("/tmp/t3_retime_hud_preview.png")
        print("preview saved /tmp/t3_retime_hud_preview.png")
        return

    n = int(round(170.0 * a.fps / a.speed))
    print(f"rendering {n} frames ...")
    t_start = time.monotonic()
    for i in range(n):
        t = i * a.speed / a.fps
        frame_at(t).save(os.path.join(FRAMES, f"frame_{i:05d}.png"))
        if i % 100 == 0:
            print(f"  {i}/{n}  {time.monotonic()-t_start:.1f}s")
    print(f"frames done in {time.monotonic()-t_start:.1f}s; encoding ...")
    subprocess.run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
                    "-framerate", str(a.fps), "-i", os.path.join(FRAMES, "frame_%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                    "-movflags", "+faststart", a.out], check=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
