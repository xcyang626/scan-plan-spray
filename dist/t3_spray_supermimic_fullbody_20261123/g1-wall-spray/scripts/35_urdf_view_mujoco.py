# -*- coding: utf-8 -*-
"""在 MuJoCo 里打开一个 URDF 模型(纯视觉, 用于看模型/看喷枪位姿).

用法:
  python 35_urdf_view_mujoco.py                                  # 默认=天工3 喷枪包
  python 35_urdf_view_mujoco.py --urdf <x.urdf> [--free] [--png out.png] [--no-viewer]

默认 URDF: ~/桌面/tiangong3/tiangong3_airbrush/tiangong3.urdf
生成产物: models/tiangong3_airbrush_mjcf/tiangong3_airbrush_scene.xml
          models/tiangong3_airbrush_mjcf/meshes/ (指向原 STL 的软链 + 超限网格转出的 OBJ)

几点约定:
  - 纯视觉场景, 不生成碰撞体(contype=0), 不做接触/动力学; 关节滑条/FK 照常可用.
  - MuJoCo 的 STL 解码器硬限 200000 面; 超限网格自动转 OBJ 再喂给 MuJoCo, 几何不变.
  - 底盘默认焊死(pelvis 固定在世界), 按零位把最低点贴到地面; --free 则加 freejoint(会倒).
  - 喷枪链(airbrush*)默认高亮成橙色, 方便在整机上找工具; --no-highlight 关掉.
"""
import argparse
import os
import struct
import sys
import time
import xml.etree.ElementTree as ET

import mujoco
import mujoco.viewer
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_URDF = "~/桌面/tiangong3/tiangong3_airbrush/tiangong3.urdf"
OUT_DIR = os.path.join(BASE, "models/tiangong3_airbrush_mjcf")
MAX_STL_FACES = 200000          # MuJoCo stl_decoder 上限
TOOL_RGBA = "1.0 0.45 0.10 1"   # 喷枪高亮色
BODY_RGBA = "0.76 0.77 0.80 1"  # 机身默认色(URDF 里的灰)


# ---------------------------------------------------------------- URDF 解析
def _f(tag, attr, default=None):
    v = tag.get(attr) if tag is not None else None
    return default if v is None else v


def _vec(s, n=3, default=(0.0, 0.0, 0.0)):
    if not s:
        return np.array(default, dtype=float)
    a = np.array([float(x) for x in s.replace(",", " ").split()], dtype=float)
    if len(a) != n:
        raise ValueError(f"期望 {n} 个数, 得到 {s!r}")
    return a


def _rpy_to_quat(rpy):
    """URDF 固定轴 rpy => MJCF quat (w x y z); R = Rz(y)Ry(p)Rx(r)."""
    r, p, y = rpy
    cr, sr = np.cos(r / 2), np.sin(r / 2)
    cp, sp = np.cos(p / 2), np.sin(p / 2)
    cy, sy = np.cos(y / 2), np.sin(y / 2)
    return np.array([cr * cp * cy + sr * sp * sy,
                     sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy,
                     cr * cp * sy - sr * sp * cy])


def _stl_faces(path):
    """返回 (面数, 顶点数组[N,3,3]); 只支持二进制 STL."""
    sz = os.path.getsize(path)
    with open(path, "rb") as fh:
        head = fh.read(84)
    if len(head) < 84:
        raise ValueError(f"STL 太小: {path}")
    n = struct.unpack("<I", head[80:84])[0]
    if 84 + 50 * n != sz:  # ASCII STL 或格式不符
        return None, None
    with open(path, "rb") as fh:
        fh.read(84)
        data = fh.read(50 * n)
    a = np.frombuffer(data, dtype=np.uint8).reshape(n, 50)
    v = a[:, 12:48].copy().view(np.float32).reshape(n, 3, 3).astype(np.float64)
    return n, v


def stl_to_obj(src, dst):
    """二进制 STL -> OBJ(顶点去重); 返回 (面数, 唯一顶点数). 几何不变, 只为绕开 MuJoCo 面数上限."""
    n, v = _stl_faces(src)
    if n is None:
        raise ValueError(f"不是二进制 STL: {src}")
    uniq, inv = np.unique(v.reshape(-1, 3), axis=0, return_inverse=True)
    faces = inv.reshape(n, 3) + 1
    with open(dst, "w") as f:
        f.write("\n".join(f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in uniq))
        f.write("\n")
        f.write("\n".join(f"f {i} {j} {k}" for i, j, k in faces))
        f.write("\n")
    return n, len(uniq)


class Urdf:
    def __init__(self, path):
        self.path = os.path.abspath(os.path.expanduser(path))
        self.dir = os.path.dirname(self.path)
        root = ET.parse(self.path).getroot()
        self.name = root.get("name") or "model"
        self.links = {l.get("name"): l for l in root.findall("link")}
        self.joints = []          # 保持 URDF 顺序
        self.children = {}        # parent -> [joint dict]
        for j in root.findall("joint"):
            o = j.find("origin")
            ax = j.find("axis")
            lim = j.find("limit")
            d = dict(name=j.get("name"), type=j.get("type"),
                     parent=j.find("parent").get("link"),
                     child=j.find("child").get("link"),
                     xyz=_vec(_f(o, "xyz")), rpy=_vec(_f(o, "rpy")),
                     axis=_vec(_f(ax, "xyz"), default=(0.0, 0.0, 1.0)),
                     lower=float(_f(lim, "lower", "0")) if lim is not None else None,
                     upper=float(_f(lim, "upper", "0")) if lim is not None else None)
            self.joints.append(d)
            self.children.setdefault(d["parent"], []).append(d)
        child_links = {j["child"] for j in self.joints}
        roots = [n for n in self.links if n not in child_links]
        if len(roots) != 1:
            raise ValueError(f"URDF 根 link 不唯一: {roots}")
        self.root = roots[0]

    def mesh_path(self, filename):
        fn = filename.replace("package://", "")
        # package://<pkg>/meshes/x.STL 这种, 去掉包名后按 URDF 目录找
        cand = [os.path.join(self.dir, fn)]
        parts = fn.split("/")
        if len(parts) > 1:
            cand.append(os.path.join(self.dir, "/".join(parts[1:])))
        for c in cand:
            if os.path.exists(c):
                return os.path.abspath(c)
        raise FileNotFoundError(f"找不到网格 {filename} (URDF 目录 {self.dir})")

    def visuals(self, link):
        out = []
        for vis in self.links[link].findall("visual"):
            g = vis.find("geometry/mesh")
            if g is None:
                continue
            o = vis.find("origin")
            col = vis.find("material/color")
            rgba = None
            if col is not None and col.get("rgba"):
                rgba = " ".join(f"{float(x):.4g}" for x in _vec(col.get("rgba"), 4))
            out.append(dict(file=g.get("filename"),
                            scale=_vec(_f(g, "scale"), default=(1.0, 1.0, 1.0)),
                            xyz=_vec(_f(o, "xyz")), rpy=_vec(_f(o, "rpy")), rgba=rgba))
        return out


# ---------------------------------------------------------------- MJCF 生成
def build_mesh_assets(urdf, mesh_dir, report):
    """把 URDF 用到的网格铺到 mesh_dir: 正常 STL 用软链, 超 200k 面转 OBJ."""
    os.makedirs(mesh_dir, exist_ok=True)
    assets = {}   # 源绝对路径 -> (MJCF 里的文件名, 面数)
    for link in urdf.links:
        for v in urdf.visuals(link):
            src = urdf.mesh_path(v["file"])
            if src in assets:
                continue
            stem, ext = os.path.splitext(os.path.basename(src))
            n_faces, _ = _stl_faces(src) if ext.lower() == ".stl" else (None, None)
            if n_faces is not None and n_faces > MAX_STL_FACES:
                name = f"{stem}.obj"
                dst = os.path.join(mesh_dir, name)
                n, nv = stl_to_obj(src, dst)
                report.append(f"  转 OBJ  {stem}{ext} {n} 面 -> {name} ({nv} 顶点)")
            else:
                name = os.path.basename(src)
                dst = os.path.join(mesh_dir, name)
                if os.path.lexists(dst):
                    os.remove(dst)
                os.symlink(src, dst)
            assets[src] = (name, n_faces)
    return assets


def emit_mjcf(urdf, mesh_dir, out_xml, assets, pelvis_z=0.0, free=False, highlight=True,
              stat=None):
    lines = []
    w = lines.append
    w('<?xml version="1.0"?>')
    w(f'<!-- 由 scripts/35_urdf_view_mujoco.py 从 {os.path.basename(urdf.path)} 生成, 勿手改 -->')
    w(f'<mujoco model="{urdf.name}_view">')
    w('  <compiler angle="radian" meshdir="meshes/" balanceinertia="true"/>')
    w('  <option timestep="0.002" cone="elliptic" impratio="10"/>')
    if stat is not None:
        # viewer 默认相机用 statistic 取景; 视觉几何 contype=0 时自动统计会退化, 必须显式给
        c, e = stat
        w('  <statistic center="%.4f %.4f %.4f" extent="%.4f"/>' % (c[0], c[1], c[2], e))
    w('  <visual>')
    w('    <global offwidth="1920" offheight="1440"/>')
    w('    <headlight ambient="0.26 0.26 0.27" diffuse="0.45 0.45 0.45" specular="0.20 0.20 0.20"/>')
    w('  </visual>')
    w('  <default>')
    w('    <default class="view">')
    w('      <joint damping="0.4" armature="0.02" frictionloss="0.05"/>')
    w(f'      <geom contype="0" conaffinity="0" rgba="{BODY_RGBA}" group="1"/>')
    w('    </default>')
    w('  </default>')

    w('  <asset>')
    for src, (name, n_faces) in assets.items():
        mname = os.path.splitext(name)[0].replace(".", "_")
        w(f'    <mesh name="{mname}" file="{name}"/>')
    w('    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.30 0.34 0.40"')
    w('             rgb2="0.02 0.02 0.03" width="512" height="3072"/>')
    w('    <texture name="grid" type="2d" builtin="checker" rgb1="0.62 0.64 0.68"')
    w('             rgb2="0.50 0.52 0.56" width="512" height="512"/>')
    w('    <material name="grid" texture="grid" texrepeat="10 10" reflectance="0.12"/>')
    w('  </asset>')

    w('  <worldbody>')
    w('    <light name="key" pos="2.0 -1.8 2.6" dir="-0.55 0.5 -1" directional="true"')
    w('           diffuse="0.60 0.60 0.57" specular="0.20 0.20 0.20" castshadow="false"/>')
    w('    <light name="fill" pos="-2.0 -1.6 1.8" dir="0.7 0.6 -0.6" directional="true"')
    w('           diffuse="0.20 0.21 0.24"/>')
    w('    <geom name="floor" type="plane" size="12 12 0.05" pos="0 0 0" material="grid"')
    w('          contype="0" conaffinity="0"/>')
    w('    <camera name="three_quarter" pos="2.0 -2.2 1.55" mode="targetbody" target="pelvis"')
    w('            xyaxes="0.74 0.67 0 -0.28 0.31 0.91"/>')

    # 机身: 自顶向下递归
    def emit_body(link, joint, indent):
        pad = " " * indent
        attrs = []
        if link == urdf.root:
            attrs.append(f'pos="0 0 {pelvis_z:.5f}"')
        elif joint is not None:
            q = _rpy_to_quat(joint["rpy"])
            attrs.append('pos="%.6g %.6g %.6g"' % tuple(joint["xyz"]))
            attrs.append('quat="%.6g %.6g %.6g %.6g"' % tuple(q))
        w(f'{pad}<body name="{link}" {" ".join(attrs)}>')
        pad2 = " " * (indent + 2)
        if link == urdf.root and free:
            w(f'{pad2}<freejoint name="root"/>')
        # 惯性(URDF 全惯量 -> MJCF fullinertia, 注意后三者顺序不同)
        ine = urdf.links[link].find("inertial")
        if ine is not None:
            o = ine.find("origin")
            m = ine.find("mass")
            I = ine.find("inertia")
            if m is not None and I is not None:
                g = lambda a: float(_f(I, a, "0"))
                w(f'{pad2}<inertial pos="%.6g %.6g %.6g" mass="%.6g" '
                  'fullinertia="%.6g %.6g %.6g %.6g %.6g %.6g"/>'
                  % (*_vec(_f(o, "xyz")), float(m.get("value")),
                     g("ixx"), g("iyy"), g("izz"), g("ixy"), g("ixz"), g("iyz")))
        # 关节
        if joint is not None and joint["type"] != "fixed":
            jt = {"revolute": "hinge", "continuous": "hinge",
                  "prismatic": "slide"}.get(joint["type"])
            if jt is None:
                raise ValueError(f"不支持的关节类型 {joint['type']} ({joint['name']})")
            s = f'{pad2}<joint name="{joint["name"]}" type="{jt}" axis="%.6g %.6g %.6g"' \
                % tuple(joint["axis"])
            if jt == "hinge" and joint["type"] == "continuous":
                pass
            elif joint["lower"] is not None and joint["upper"] is not None:
                s += ' range="%.6g %.6g" limited="true"' % (joint["lower"], joint["upper"])
            w(s + "/>")
        # 视觉几何
        for v in urdf.visuals(link):
            src = urdf.mesh_path(v["file"])
            mname = os.path.splitext(assets[src][0])[0].replace(".", "_")
            rgba = v["rgba"]
            if highlight and link.startswith("airbrush"):
                rgba = TOOL_RGBA
            s = f'{pad2}<geom name="{link}_vis" class="view" type="mesh" mesh="{mname}"'
            if rgba:
                s += f' rgba="{rgba}"'
            if np.any(v["scale"] != 1.0):
                s += ' scale="%.6g %.6g %.6g"' % tuple(v["scale"])
            if np.any(v["xyz"] != 0) or np.any(v["rpy"] != 0):
                s += ' pos="%.6g %.6g %.6g" quat="%.6g %.6g %.6g %.6g"' % (
                    *v["xyz"], *_rpy_to_quat(v["rpy"]))
            w(s + "/>")
        for j in urdf.children.get(link, []):
            emit_body(j["child"], j, indent + 2)
        w(f'{pad}</body>')

    emit_body(urdf.root, None, 4)
    w('  </worldbody>')
    w('</mujoco>')
    tmp = out_xml + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, out_xml)


def world_aabb(model, pelvis_z, free):
    """零位下的世界 AABB(用 geom 世界 AABB 角点); 返回 (lo, hi)."""
    data = mujoco.MjData(model)
    if free:
        data.qpos[2] = pelvis_z
    mujoco.mj_forward(model, data)
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for g in range(model.ngeom):
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        c = data.geom_xpos[g]
        R = data.geom_xmat[g].reshape(3, 3)
        h = model.geom_aabb[g][3:]
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    p = c + R @ (np.array([sx, sy, sz]) * h)
                    lo = np.minimum(lo, p)
                    hi = np.maximum(hi, p)
    return lo, hi


def main():
    ap = argparse.ArgumentParser(description="URDF -> MuJoCo 可视场景")
    ap.add_argument("--urdf", default=DEFAULT_URDF, help="URDF 路径")
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "tiangong3_airbrush_scene.xml"))
    ap.add_argument("--free", action="store_true", help="加 freejoint(默认底盘焊死)")
    ap.add_argument("--no-highlight", dest="highlight", action="store_false", help="不高亮喷枪")
    ap.add_argument("--png", default=None, help="只离屏渲染一张图到该路径(不开 viewer)")
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=1200)
    ap.add_argument("--no-viewer", dest="viewer", action="store_false", help="只生成场景不打开窗口")
    a = ap.parse_args()

    urdf = Urdf(os.path.expanduser(a.urdf))
    out_xml = os.path.expanduser(a.out)
    out_dir = os.path.dirname(out_xml)
    mesh_dir = os.path.join(out_dir, "meshes")
    os.makedirs(out_dir, exist_ok=True)

    print(f"URDF: {urdf.path}")
    print(f"根 link: {urdf.root}   link {len(urdf.links)}   joint {len(urdf.joints)}")
    report = []
    assets = build_mesh_assets(urdf, mesh_dir, report)
    print(f"网格: {len(assets)} 个(其中转 OBJ {len(report)} 个)")
    for r in report:
        print(r)

    # 两遍: 先零位编译量最低点, 再把整机抬到地面上重写
    emit_mjcf(urdf, mesh_dir, out_xml, assets, pelvis_z=0.0, free=a.free,
              highlight=a.highlight)
    m0 = mujoco.MjModel.from_xml_path(out_xml)
    lo0, hi0 = world_aabb(m0, 0.0, a.free)
    dz = -float(lo0[2])
    lo = lo0 + np.array([0.0, 0.0, dz])
    hi = hi0 + np.array([0.0, 0.0, dz])
    stat = (0.5 * (lo + hi), float(np.max(hi - lo)))  # viewer 默认相机距离 = 1.5*extent
    emit_mjcf(urdf, mesh_dir, out_xml, assets, pelvis_z=dz, free=a.free,
              highlight=a.highlight, stat=stat)
    model = mujoco.MjModel.from_xml_path(out_xml)
    print(f"场景: {out_xml}")
    print(f"编译: nbody {model.nbody} njnt {model.njnt} ngeom {model.ngeom} "
          f"nmesh {model.nmesh} nq {model.nq}  离地补偿 {dz:.4f} m")
    lo, hi = world_aabb(model, dz, a.free)
    print(f"自检: 零位包围盒 z {lo[2]:+.5f} .. {hi[2]:+.5f} m, "
          f"高 {hi[2] - lo[2]:.3f} m, 肩宽/进深 {hi[1] - lo[1]:.3f} m")

    if a.png:
        r = mujoco.Renderer(model, height=a.height, width=a.width)
        data = mujoco.MjData(model)
        if a.free:
            data.qpos[2] = dz
        mujoco.mj_forward(model, data)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(model, cam)
        cam.lookat[:] = 0.5 * (lo + hi)
        cam.distance = 1.45 * float(np.max(hi - lo))
        cam.azimuth, cam.elevation = 325, -8
        r.update_scene(data, camera=cam)
        img = r.render()
        try:
            from PIL import Image
            Image.fromarray(img).save(os.path.expanduser(a.png))
        except ImportError:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            plt.imsave(os.path.expanduser(a.png), img)
        print(f"出图: {a.png}")
        return

    if not a.viewer:
        return
    print("打开 MuJoCo 窗口(Ctrl+鼠标 旋转, 双击选物体, Space 暂停, 右侧关节滑条)")
    print("初始视角显式给定: 3/4 前方, 距离 %.2f m" % (1.5 * float(np.max(hi - lo))))
    data = mujoco.MjData(model)
    with mujoco.viewer.launch_passive(model, data) as v:
        v.cam.lookat[:] = 0.5 * (lo + hi)
        v.cam.distance = 1.5 * float(np.max(hi - lo))
        v.cam.azimuth, v.cam.elevation = 325, -10
        # 只做 forward 不步进: 否则腰/臂在重力下垂下去, 看不到 URDF 零位姿态.
        # 拖 Joint 面板的滑条改 qpos, 下一帧 forward 就生效.
        while v.is_running():
            mujoco.mj_forward(model, data)
            v.sync()
            time.sleep(1.0 / 60.0)


if __name__ == "__main__":
    sys.exit(main())
