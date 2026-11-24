# -*- coding: utf-8 -*-
"""69 = 把 68 复算的 1.46 m 行 6 个点写回计划(方案 A, 只改 q/派生量).

用法:
  python3 scripts/69_apply_row0_patch.py \
      --src station/t3_plans/plan_CE_1row_fast_arc05 \
      --patch station/t3_plans/row0_ik_patch.npz \
      --out station/t3_plans/plan_CE_1row_fast_arc05_ikfix

不覆盖原计划; 输出新目录. 只做离线数值替换, 不发运动/喷涂指令.
"""
import argparse
import importlib.util as _su
import json
import os
import shutil

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, fname):
    sp = _su.spec_from_file_location(
        name, os.path.join(BASE, "scripts", fname))
    mod = _su.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


NS = _load("ns24", "24b_nozzle_nullspace_og.py")
NS.O_USE = np.array([-0.0750, 0.0, -0.0722 - 0.044])
NS.O_N = NS.O_USE.copy()
NS.N_AX = np.array([0.0, 0.0, -1.0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--patch", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src = os.path.abspath(a.src)
    out = os.path.abspath(a.out)
    d = dict(np.load(os.path.join(src, "trajectory.npz"), allow_pickle=True))
    meta = json.load(open(os.path.join(src, "trajectory_meta.json"),
                          encoding="utf8"))
    p = np.load(a.patch)
    q = d["q"].astype(float).copy()
    u = d["wall_u"].astype(float)
    h = d["wall_h"].astype(float)
    kind = d["kind"].astype(str)
    pe = d["pos_err"].astype(float).copy()
    ae = d["axis_err"].astype(float).copy()
    ik = d["ik_ok"].astype(bool).copy()
    # 只允许改最上面一行(h 最大), 否则两行版同 u 的下一行会被误改
    h_row0 = float(np.max(h[kind == "stroke"]))
    stroke_idx = np.where((kind == "stroke")
                          & (np.abs(h - h_row0) < 1e-3))[0]
    rows = []
    for pu, pq, ppe, pae in zip(p["u"], p["q"], p["pos_err"], p["axis_err"]):
        cand = stroke_idx[np.argmin(np.abs(u[stroke_idx] - pu))]
        if abs(u[cand] - pu) > 1e-3:
            raise SystemExit(f"找不到 u={pu} 的 stroke 点")
        old_wr = q[cand, 9]
        q[cand] = pq
        pe[cand] = ppe
        ae[cand] = pae
        ik[cand] = bool(ppe <= 0.0035 and pae <= np.deg2rad(3.0))
        rows.append({"i": int(cand), "u": float(u[cand]),
                     "old_wr_roll": float(old_wr),
                     "new_wr_roll": float(pq[9]),
                     "pos_err_mm": float(ppe * 1000.0),
                     "axis_err_deg": float(np.degrees(pae)),
                     "ik_ok": bool(ik[cand])})
        print(f"[69] i={cand} u={u[cand]:.3f} wr_roll {old_wr:+.4f} -> "
              f"{pq[9]:+.4f} pos {ppe*1000:.2f}mm "
              f"ax {np.degrees(pae):.2f}deg ok={ik[cand]}")

    # 重算 FK 派生量(整条, 保证 nozzle/wrist/gun 与新 q 一致)
    pz = d["pelvis"].astype(float)
    pn, an, pw, R, _, _, _ = NS.fk_nozzle_jac(q, pz)
    d["q"] = q
    d["rob_xyz"] = pn
    d["nozzle_xyz"] = pn
    d["wrist_xyz"] = pw
    d["nozzle_axis"] = an
    d["hand_down_vec"] = R @ NS.E_Y
    d["gun_off_yz"] = np.einsum("nij,j->ni", R, NS.O_USE)[:, 1:3]
    d["pos_err"] = pe
    d["axis_err"] = ae
    d["ik_ok"] = ik
    d["cls"] = np.where(ik, "green", "red")
    # 补丁点的枪身硬校验(1.46 行 h>=肩: 要求外侧 y<=-20mm 且 z>=+20mm)
    sh = pz + 0.34886
    for r in rows:
        i = r["i"]
        d["gun_ok"][i] = bool(d["gun_off_yz"][i, 0] <= -0.02
                              and d["gun_off_yz"][i, 1] >= 0.02)

    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "trajectory.npz"), **d)
    meta = dict(meta)
    meta.update({
        "method": str(meta.get("method", "")) + "_ikfixA",
        "row0_ik_patch": {
            "patch_file": os.path.abspath(a.patch),
            "scheme": "A: 平滑优先, 保留 2 点 4.9/5.7mm",
            "points": rows,
        },
        "n_points": len(q),
    })
    json.dump(meta, open(os.path.join(out, "trajectory_meta.json"), "w",
                         encoding="utf8"), ensure_ascii=False, indent=1)
    for f in ("spray_timeline.json", "path_preview.png"):
        s = os.path.join(src, f)
        if os.path.exists(s):
            shutil.copy2(s, os.path.join(out, f))
    print(f"[69] out {out} ({len(q)} 点)")
    # 局部平滑性复核
    m = [(r["i"]) for r in rows]
    lo, hi = max(0, min(m) - 3), min(len(q), max(m) + 4)
    dq = np.abs(np.diff(q[lo:hi], axis=0)).max(1)
    print(f"[69] 补丁段 dq max {dq.max():.4f} rad/步 "
          f"(原计划同段 {np.abs(np.diff(d['q'][lo:hi], axis=0)).max(1).max():.4f} 已写回)")


if __name__ == "__main__":
    main()
