#!/usr/bin/env python3
"""从 gun90 视觉 MJCF 生成训练用 MJCF（凸包碰撞 + sites）.

做四件事：
1. `meshdir="meshes/"` -> `meshdir=""`，所有视觉 mesh 的 file 加 `meshes/` 前缀；
2. 把 `tiangong3_urdf/meshes_convex/*.STL` 复制到 `models/tiangong3_mjcf/meshes_convex/`，
   并为每个视觉 mesh 加一个同名 `*_collision` mesh + geom；
3. 脚踝碰撞 geom 命名为 `left_foot_collision` / `right_foot_collision`（condim=3）；
4. 加 sites：nozzle_tip / left_foot / right_foot / left_hand / right_hand / pelvis / torso。

注意：这是**训练资产生成器**，不是最终物理标定。碰撞形状/摩擦/执行器仍需实机校验。
用法：
    python supermimic_t3/assets/build_training_xml.py
    python supermimic_t3/assets/build_training_xml.py --check
"""

from __future__ import annotations

import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from supermimic_t3.paths import MJCF_DIR, MJCF_GUN90, MJCF_TRAINING, URDF_CONVEX

# 这些 link 的碰撞 geom 用脚底命名，便于 foot_friction/接触奖励。
FOOT_LINKS = {
    "ankle_roll_l_link": "left_foot_collision",
    "ankle_roll_r_link": "right_foot_collision",
}

# 需要加的 site（body, site 名, pos）
SITES = (
    ("right_nozzle_link", "nozzle_tip", "-0.075 0 -0.0722"),
    ("ankle_roll_l_link", "left_foot", "0 0 0"),
    ("ankle_roll_r_link", "right_foot", "0 0 0"),
    ("wrist_roll_l_link", "left_hand", "0 0 0"),
    ("wrist_roll_r_link", "right_hand", "0 0 0"),
    ("robot_root", "pelvis", "0 0 0"),
    ("waist_pitch_link", "torso", "0 0 0"),
    ("waist_pitch_link", "imu_site", "0 0 0"),
)


def _mesh_name_from_file(file_attr: str) -> str:
    return Path(file_attr).stem


def _copy_convex_meshes() -> None:
    dst = MJCF_DIR / "meshes_convex"
    dst.mkdir(exist_ok=True)
    if not URDF_CONVEX.exists():
        raise FileNotFoundError(f"缺少凸包目录: {URDF_CONVEX}")
    for p in URDF_CONVEX.glob("*.STL"):
        shutil.copy2(p, dst / p.name)
    # 也接受小写扩展名
    for p in URDF_CONVEX.glob("*.stl"):
        shutil.copy2(p, dst / p.name)
    print(f"[OK] 凸包 mesh -> {dst} ({len(list(dst.glob('*')))} 个)")


def build() -> Path:
    _copy_convex_meshes()
    tree = ET.parse(MJCF_GUN90)
    root = tree.getroot()

    compiler = root.find("compiler")
    if compiler is None:
        raise RuntimeError("MJCF 缺少 <compiler>")
    compiler.set("meshdir", "")

    asset = root.find("asset")
    if asset is None:
        raise RuntimeError("MJCF 缺少 <asset>")

    # 1) 视觉 mesh 路径加 meshes/ 前缀，并收集 basename
    mesh_basenames: list[str] = []
    for mesh in list(asset.findall("mesh")):
        file_attr = mesh.get("file", "")
        if not file_attr:
            continue
        if not file_attr.startswith("meshes/"):
            mesh.set("file", f"meshes/{file_attr}")
        name = mesh.get("name") or _mesh_name_from_file(file_attr)
        if name and name not in ("airbrush_fixed",):
            mesh_basenames.append(name)

    # 2) 加碰撞 mesh（同名 _collision）
    existing = {m.get("name") for m in asset.findall("mesh")}
    for name in mesh_basenames:
        cname = f"{name}_collision"
        if cname in existing:
            continue
        ET.SubElement(
            asset,
            "mesh",
            {
                "name": cname,
                "content_type": "model/stl",
                "file": f"meshes_convex/{name}.STL",
            },
        )

    # 3) 给每个 body 的视觉 geom 加碰撞 geom
    body_by_name = {
        b.get("name"): b for b in root.iter("body") if b.get("name")
    }
    added = 0
    for name, body in body_by_name.items():
        visual_meshes = [
            g.get("mesh") for g in body.findall("geom")
            if g.get("type") == "mesh" and g.get("mesh")
        ]
        if not visual_meshes:
            continue
        # 只取第一个视觉 mesh（一个 body 通常只有一个）
        mesh_name = visual_meshes[0]
        if mesh_name not in mesh_basenames:
            continue
        cname = FOOT_LINKS.get(name, f"{mesh_name}_collision")
        # 避免重复
        if any(g.get("name") == cname for g in body.findall("geom")):
            continue
        geom = ET.SubElement(
            body,
            "geom",
            {
                "name": cname,
                "type": "mesh",
                "mesh": f"{mesh_name}_collision",
                "contype": "1",
                "conaffinity": "1",
                "condim": "3" if name in FOOT_LINKS else "1",
                "group": "3",
                "rgba": "0.2 0.8 0.2 0.15",
            },
        )
        if name in FOOT_LINKS:
            geom.set("priority", "1")
            geom.set("friction", "0.6 0.005 0.0001")
        added += 1

    # 喷嘴碰撞：小 sphere，避免高面数 airbrush mesh
    nozzle = body_by_name.get("right_nozzle_link")
    if nozzle is not None and not any(
        g.get("name") == "nozzle_collision" for g in nozzle.findall("geom")
    ):
        ET.SubElement(
            nozzle,
            "geom",
            {
                "name": "nozzle_collision",
                "type": "sphere",
                "size": "0.02",
                "pos": "-0.075 0 -0.0722",
                "contype": "1",
                "conaffinity": "1",
                "condim": "1",
                "group": "3",
                "rgba": "1.0 0.35 0.05 0.25",
            },
        )
        added += 1

    # 4) sites
    for body_name, site_name, pos in SITES:
        body = body_by_name.get(body_name)
        if body is None:
            print(f"[WARN] 找不到 body {body_name}，跳过 site {site_name}")
            continue
        if any(s.get("name") == site_name for s in body.findall("site")):
            continue
        ET.SubElement(
            body,
            "site",
            {
                "name": site_name,
                "pos": pos,
                "size": "0.01",
                "rgba": "1 0.2 0.2 1",
            },
        )

    # 视觉 geom 关闭碰撞（保留 mesh 显示）
    for body in root.iter("body"):
        for g in body.findall("geom"):
            if g.get("type") == "mesh" and not g.get("name", "").endswith("_collision"):
                g.set("contype", "0")
                g.set("conaffinity", "0")
                g.set("group", "2")

    # IMU sensors（mjlab 的观测组读 robot/imu_ang_vel、robot/imu_lin_vel）
    sensor = root.find("sensor")
    if sensor is None:
        sensor = ET.SubElement(root, "sensor")
    for tag, name in (("gyro", "imu_ang_vel"),
                      ("velocimeter", "imu_lin_vel"),
                      ("accelerometer", "imu_lin_acc")):
        if not any(s.get("name") == name for s in sensor):
            ET.SubElement(sensor, tag, {"name": name, "site": "imu_site"})

    tree.write(MJCF_TRAINING, encoding="utf-8", xml_declaration=True)
    print(f"[OK] 写入 {MJCF_TRAINING}（新增 {added} 个碰撞 geom）")
    return MJCF_TRAINING


def check() -> None:
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(MJCF_TRAINING))
    print(f"[CHECK] nbody={m.nbody} njnt={m.njnt} nq={m.nq} ngeom={m.ngeom} nsite={m.nsite}")
    print("[CHECK] sites:", [
        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, i) for i in range(m.nsite)
    ])
    print("[CHECK] free joints:", [
        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
    ])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="生成后用 mujoco 加载检查")
    args = ap.parse_args()
    build()
    if args.check:
        check()


if __name__ == "__main__":
    main()
