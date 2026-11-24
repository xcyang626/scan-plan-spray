# -*- coding: utf-8 -*-
"""用 IsaacLab 的 URDF converter 把 URDF 转 USD, 并在 Isaac Sim GUI 里打开查看."""
import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--urdf", required=True)
parser.add_argument("--usd-dir", required=True)
parser.add_argument("--usd-name", default="tiangong3_airbrush.usd")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
sim = app_launcher.app

from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg  # noqa: E402

cfg = UrdfConverterCfg(
    asset_path=os.path.abspath(args.urdf),
    usd_dir=os.path.abspath(args.usd_dir),
    usd_file_name=args.usd_name,
    force_usd_conversion=True,
    make_instanceable=False,
    fix_base=True,
    merge_fixed_joints=False,
    joint_drive=None,
)
conv = UrdfConverter(cfg)
print("[isaac] USD:", conv.usd_path, flush=True)

import omni.usd  # noqa: E402
from pxr import Gf, UsdGeom  # noqa: E402

omni.usd.get_context().open_stage(conv.usd_path)
print("[isaac] stage opened", flush=True)

# 放一个相机, 看机器人整体(URDF 零位 pelvis 在原点, 脚在 z<0)
stage = omni.usd.get_context().get_stage()
cam_path = "/World/ViewCam"
cam = UsdGeom.Camera.Define(stage, cam_path)
eye = Gf.Vec3d(2.8, -2.8, 1.2)
target = Gf.Vec3d(0.0, 0.0, 0.0)
up = Gf.Vec3d(0.0, 0.0, 1.0)
f = (target - eye).GetNormalized()
z = -f
x = up ^ z
x.Normalize()
y = z ^ x
m = Gf.Matrix4d(x[0], x[1], x[2], 0,
                y[0], y[1], y[2], 0,
                z[0], z[1], z[2], 0,
                eye[0], eye[1], eye[2], 1)
xf = UsdGeom.Xformable(cam)
xf.ClearXformOpOrder()
xf.AddTransformOp().Set(m)
try:
    import omni.kit.viewport.utility as vp_util
    vp = vp_util.get_active_viewport()
    vp.camera_path = cam_path
    print("[isaac] viewport camera set", flush=True)
except Exception as exc:  # noqa: BLE001
    print("[isaac] viewport camera warning:", exc, flush=True)

print("[isaac] GUI running; close the window to exit", flush=True)
while sim.is_running():
    sim.update()
