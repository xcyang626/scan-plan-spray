# -*- coding: utf-8 -*-
"""在 Isaac Sim 里回放喷涂计划: 机器人跟 qpos, 墙面画计划轨迹.

- 用 IsaacLab 的 URDF converter 把带喷枪的 URDF 转 USD(浮动基座);
- 读 30Hz 全关节 qpos(airbrush_motion.npz);
- 墙面放一块半透明板 + 计划墙面轨迹曲线 + 移动落点球;
- 浮动基座固定在 z=0.99, 每帧写关节位置, GUI 里看机器人走线.
"""
import argparse
import json
import os
import time

import numpy as np

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--urdf", required=True)
parser.add_argument("--plan", required=True)
parser.add_argument("--motion", required=True)
parser.add_argument("--usd-dir", required=True)
parser.add_argument("--speed", type=float, default=1.0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
sim = app_launcher.app

from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg  # noqa: E402

cfg = UrdfConverterCfg(
    asset_path=os.path.abspath(args.urdf),
    usd_dir=os.path.abspath(args.usd_dir),
    usd_file_name="tiangong3_airbrush_play.usd",
    force_usd_conversion=True,
    make_instanceable=False,
    fix_base=False,
    merge_fixed_joints=False,
    joint_drive=None,
)
conv = UrdfConverter(cfg)
print("[play] USD:", conv.usd_path, flush=True)

import omni.usd  # noqa: E402
import omni.kit.viewport.utility as vp_util  # noqa: E402
from pxr import Gf, UsdGeom, Vt  # noqa: E402

omni.usd.get_context().open_stage(conv.usd_path)
stage = omni.usd.get_context().get_stage()
root = stage.GetDefaultPrim()
print("[play] default prim:", root.GetPath(), flush=True)

motion = np.load(args.motion)
qpos = motion["qpos"].astype(np.float32)
t30 = motion["t"].astype(float)

plan = np.load(os.path.join(args.plan, "trajectory.npz"), allow_pickle=True)
wall = plan["wall_xyz"].astype(float)
t_wp = plan["t_wp"].astype(float)
kind = plan["kind"].astype(str)

# ---- 地面 + 墙 + 轨迹 ----
def add_box(path, center, size, color, opacity=1.0):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(cube)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*center))
    xf.AddScaleOp().Set(Gf.Vec3f(*size))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    cube.CreateDisplayOpacityAttr([opacity])
    return cube

add_box("/World/Floor", (0, 0, -0.01), (3.0, 3.0, 0.02),
        (0.45, 0.47, 0.50), 1.0)
yc = float(np.median(wall[:, 1]))
zc = 0.5 * (float(wall[:, 2].min()) + float(wall[:, 2].max()))
hy = 0.5 * (float(wall[:, 1].max()) - float(wall[:, 1].min())) + 0.10
hz = 0.5 * (float(wall[:, 2].max()) - float(wall[:, 2].min())) + 0.10
add_box("/World/Wall", (0.70, yc, zc), (0.004, hy, hz), (0.20, 0.45, 0.85), 0.25)

curve = UsdGeom.BasisCurves.Define(stage, "/World/WallPath")
curve.CreateTypeAttr("linear")
curve.CreateCurveVertexCountsAttr(Vt.IntArray([len(wall)]))
curve.CreatePointsAttr([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in wall])
curve.CreateWidthsAttr(Vt.FloatArray([0.004] * len(wall)))
curve.CreateDisplayColorAttr([Gf.Vec3f(0.10, 0.95, 0.30)])

marker = UsdGeom.Sphere.Define(stage, "/World/HitMarker")
marker.CreateRadiusAttr(0.012)
xf = UsdGeom.Xformable(marker)
xf.ClearXformOpOrder()
mt = xf.AddTranslateOp()
mt.Set(Gf.Vec3d(float(wall[0][0]), float(wall[0][1]), float(wall[0][2])))
marker.CreateDisplayColorAttr([Gf.Vec3f(1.0, 0.25, 0.05)])

# ---- 相机 ----
cam = UsdGeom.Camera.Define(stage, "/World/PlayCam")
eye = Gf.Vec3d(-1.05, -1.85, 1.45)
target = Gf.Vec3d(0.34, yc, 1.02)
up = Gf.Vec3d(0, 0, 1)
f = (target - eye).GetNormalized()
z = -f
x = up ^ z
x.Normalize()
y = z ^ x
m = Gf.Matrix4d(x[0], x[1], x[2], 0, y[0], y[1], y[2], 0,
                z[0], z[1], z[2], 0, eye[0], eye[1], eye[2], 1)
cxf = UsdGeom.Xformable(cam)
cxf.ClearXformOpOrder()
cxf.AddTransformOp().Set(m)
try:
    vp_util.get_active_viewport().camera_path = "/World/PlayCam"
except Exception as exc:  # noqa: BLE001
    print("[play] viewport camera warning:", exc, flush=True)

# ---- 关节映射 ----
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.prims import Articulation  # noqa: E402

world = World(stage_units_in_meters=1.0)
world.reset()
art = Articulation(prim_paths_expr=str(root.GetPath()))
art.initialize()
dof_names = list(art.dof_names)
print("[play] dofs:", len(dof_names), dof_names, flush=True)

NAMES = [
    "hip_pitch_l_joint", "hip_roll_l_joint", "hip_yaw_l_joint",
    "knee_pitch_l_joint", "ankle_pitch_l_joint", "ankle_roll_l_joint",
    "hip_pitch_r_joint", "hip_roll_r_joint", "hip_yaw_r_joint",
    "knee_pitch_r_joint", "ankle_pitch_r_joint", "ankle_roll_r_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "head_yaw_joint", "head_pitch_joint",
    "shoulder_pitch_l_joint", "shoulder_roll_l_joint", "shoulder_yaw_l_joint",
    "elbow_pitch_l_joint", "elbow_yaw_l_joint",
    "wrist_pitch_l_joint", "wrist_roll_l_joint",
    "shoulder_pitch_r_joint", "shoulder_roll_r_joint", "shoulder_yaw_r_joint",
    "elbow_pitch_r_joint", "elbow_yaw_r_joint",
    "wrist_pitch_r_joint", "wrist_roll_r_joint",
]
ids = [dof_names.index(n) for n in NAMES]
print("[play] mapped", len(ids), "joints", flush=True)

n_frames = len(qpos)
dt = 1.0 / 30.0
acc = 0.0
frame = 0
last = time.monotonic()
while sim.is_running():
    now = time.monotonic()
    wall_dt = min(now - last, 0.1)
    last = now
    acc += wall_dt * 30.0 * args.speed
    if acc >= 1.0:
        step = int(acc)
        acc -= step
        frame = (frame + step) % n_frames
        art.set_world_poses(positions=np.array([[0.0, 0.0, 0.99]]),
                            orientations=np.array([[1.0, 0.0, 0.0, 0.0]]))
        art.set_joint_positions(qpos[frame, 7:38][None, :], joint_indices=ids)
        tw = t30[frame]
        wi = int(np.clip(np.interp(tw, t_wp, np.arange(len(wall))), 0, len(wall) - 1))
        mt.Set(Gf.Vec3d(float(wall[wi][0]), float(wall[wi][1]), float(wall[wi][2])))
    world.step(render=True)

print("[play] done", flush=True)
