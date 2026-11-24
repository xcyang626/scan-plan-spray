# -*- coding: utf-8 -*-
"""把现有腕心规划转换成“喷嘴在腕心正下方 dz” 的喷涂计划.

几何(用户 2026-10-28 定稿):
  p_nozzle = p_wrist + [0, 0, -dz]   (世界系; 手 roll 名义姿态时)
  喷嘴到墙距离 = 腕心到墙距离 = D_WRIST
  => 墙面喷涂点 = 喷嘴沿枪轴打到墙上的点; 90° 时与喷嘴同高
  => 现有腕心 z 行(1.05~1.75) 对应喷嘴/墙面 z 行(0.95~1.65), 保持原 q 不变.

用法:
  python 23_nozzle_offset_plan.py --src <腕心plan> --out <喷嘴plan> [--dz 0.10]
输出:
  out/trajectory.npz  增加 nozzle_xyz / nozzle_offset_world, wall_h/wall_xyz 下移 dz
  out/trajectory_meta.json  行高/row_params 下移 dz, 标注 nozzle
  out/wall_path.csv / robot_path.csv  墙高下移 dz
  out/ufo_motion/view/...  原 qpos 原样复制(腕心/腿不变)
"""
import argparse
import csv
import json
import os
import shutil

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dz", type=float, default=0.10)
    a = ap.parse_args()
    src, out, dz = os.path.abspath(a.src), os.path.abspath(a.out), float(a.dz)
    if not os.path.isfile(os.path.join(src, "trajectory.npz")):
        raise SystemExit(f"源计划缺 trajectory.npz: {src}")
    if os.path.exists(out):
        raise SystemExit(f"输出目录已存在, 先换一个: {out}")
    os.makedirs(out)
    for f in ("trajectory.npz", "trajectory_meta.json", "wall_path.csv",
              "robot_path.csv", "ufo_motion"):
        p = os.path.join(src, f)
        if os.path.isdir(p):
            shutil.copytree(p, os.path.join(out, f))
        elif os.path.isfile(p):
            shutil.copy2(p, os.path.join(out, f))

    t = dict(np.load(os.path.join(src, "trajectory.npz"), allow_pickle=True))
    t["wall_h"] = np.asarray(t["wall_h"], float) - dz
    w = np.asarray(t["wall_xyz"], float).copy()
    w[:, 2] -= dz
    t["wall_xyz"] = w
    rob = np.asarray(t["rob_xyz"], float)
    off = np.array([0.0, 0.0, -dz])
    t["nozzle_xyz"] = rob + off
    t["nozzle_offset_world"] = off
    if "row_heights" in t:
        t["row_heights"] = np.asarray(t["row_heights"], float) - dz
    if "row_params" in t:
        rp_arr = np.array(t["row_params"], dtype=t["row_params"].dtype)
        rp_arr["h"] = rp_arr["h"] - dz
        t["row_params"] = rp_arr
    np.savez_compressed(os.path.join(out, "trajectory.npz"), **t)

    mp = os.path.join(out, "trajectory_meta.json")
    meta = json.load(open(mp, encoding="utf8"))
    for k in ("h_top", "h_min_row", "h_min_sprayed"):
        if isinstance(meta.get(k), (int, float)):
            meta[k] = float(meta[k]) - dz
    if isinstance(meta.get("row_heights"), list):
        meta["row_heights"] = [round(float(h) - dz, 3) for h in meta["row_heights"]]
    if isinstance(meta.get("row_params"), list):
        for r in meta["row_params"]:
            if "h" in r:
                r["h"] = round(float(r["h"]) - dz, 3)
    meta["nozzle_offset_world"] = [0.0, 0.0, -dz]
    meta["nozzle_tracked"] = True
    meta.setdefault("notes", {})["喷嘴几何"] = (
        f"喷嘴=腕心世界正下方{dz:.2f}m, 喷嘴/墙面距离与腕心一致; "
        f"原腕心行高下移{dz:.2f}m 即喷嘴/墙面行高; q 不变")
    json.dump(meta, open(mp, "w", encoding="utf8"), ensure_ascii=False, indent=2)

    # wall_path.csv
    wp = os.path.join(out, "wall_path.csv")
    rows = list(csv.DictReader(open(wp, encoding="utf8")))
    for r in rows:
        r["h_m"] = f"{float(r['h_m']) - dz:.4f}"
        r["world_z_m"] = f"{float(r['world_z_m']) - dz:.4f}"
    with open(wp, "w", newline="", encoding="utf8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)

    # robot_path.csv: 墙高下移, 腕心列不动
    rp = os.path.join(out, "robot_path.csv")
    rows = list(csv.DictReader(open(rp, encoding="utf8")))
    for r in rows:
        r["wall_h_m"] = f"{float(r['wall_h_m']) - dz:.4f}"
    with open(rp, "w", newline="", encoding="utf8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)

    print(f"[nozzle] {out}")
    print(f"[nozzle] 墙面/喷嘴行高 = 原腕心行高 - {dz:.2f}m; q 不变")
    print(f"[nozzle] 喷嘴点 = 腕心 + [0,0,{-dz:.2f}] 世界系")


if __name__ == "__main__":
    main()
