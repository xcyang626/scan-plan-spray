# -*- coding: utf-8 -*-
"""定点几何平滑 —— 只 savgol 有限位裕量的关节(默认 sy/ey), 顶限位关节不动.

诊断(2026-11-18, 旧枪14cm版): 抖动主源 sy(肩yaw,裕量0.73)/ey(肘yaw,0.36),
顶限位的 sp/wpr/wrr 贡献小且不可平滑(clip 会弹回). 本脚本对每条横行独立
savgol 指定关节, 保留端点, clip 到限位(有裕量则无损), FK 核贴墙; 超差自动降窗.
connector 不动. 只改 q, 时间轴交给 50b.

用法:
  python3 scripts/64_smooth_margin_joints.py --plan <plan> --out <new> \
      --joints 5 7 --accept-pos-mm 7.0 --waist-yaw-deg 60 --waist-rp-deg 10
"""
import argparse
import importlib.util as _su
import json
import os
import sys

import numpy as np
from scipy.signal import savgol_filter

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "scripts"))
_sp = _su.spec_from_file_location(
    "ns24", os.path.join(BASE, "scripts", "24_nozzle_nullspace.py"))
NS = _su.module_from_spec(_sp)
_sp.loader.exec_module(NS)
NS.O_USE = NS.AIRBRUSH_OFFSET.copy()
NS.N_AX = NS.AIRBRUSH_AXIS.copy()


def segments(kind, label):
    idx = np.where(kind == label)[0]
    segs = []
    if not len(idx):
        return segs
    cur = [idx[0]]
    for i in idx[1:]:
        if i == cur[-1] + 1:
            cur.append(i)
        else:
            segs.append(np.array(cur)); cur = [i]
    segs.append(np.array(cur))
    return segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--joints", type=int, nargs="+", default=[5, 7],
                    help="要平滑的关节下标(默认 sy=5 ey=7; 须有限位裕量)")
    ap.add_argument("--accept-pos-mm", type=float, default=7.0)
    ap.add_argument("--accept-ax-deg", type=float, default=5.0)
    ap.add_argument("--waist-yaw-deg", type=float, default=60.0)
    ap.add_argument("--waist-rp-deg", type=float, default=10.0)
    ap.add_argument("--safe-margin", type=float, default=0.10,
                    help="关节限位安全裕量 rad; 放宽后限位关节也能平滑(用户授权)")
    ap.add_argument("--old-gun", action="store_true",
                    help="旧枪(手下方)口径 OFFSET=(-0.075,0,-0.1162)")
    ap.add_argument("--whole", action="store_true",
                    help="整条轨迹一起 savgol(跨拐角), 避免逐行边界抹平造成"
                         "行末端零运动->时间轴长爬'一卡'")
    a = ap.parse_args()
    if a.old_gun:
        NS.O_USE = np.array([-0.0750, 0.0, -0.0722 - 0.044])
    src = os.path.abspath(a.plan); out = os.path.abspath(a.out)
    if src == out:
        raise SystemExit("--out 不能等于 --plan")
    d = dict(np.load(os.path.join(src, "trajectory.npz"), allow_pickle=True))
    meta = json.load(open(os.path.join(src, "trajectory_meta.json"), encoding="utf8"))
    q = d["q"].astype(float); kind = d["kind"].astype(str)
    wall_u = d["wall_u"].astype(float); wall_h = d["wall_h"].astype(float)
    pz = d["pelvis"].astype(float)
    wall_x = float(np.median(d["wall_xyz"].astype(float)[:, 0]))
    by = float(meta["stations"]["base"]["y"]); dw = float(meta.get("d_wrist", 0.40))
    acc_p = a.accept_pos_mm * 1e-3; acc_a = float(np.deg2rad(a.accept_ax_deg))
    a_t = np.array([1.0, 0.0, 0.0])
    safe = np.minimum(a.safe_margin, 0.35 * (NS._RAW_HI - NS._RAW_LO)); safe[1] = safe[2] = 0
    lo = NS._RAW_LO + safe; hi = NS._RAW_HI - safe
    wrp = np.deg2rad(a.waist_rp_deg); wyaw = np.deg2rad(a.waist_yaw_deg)
    for k in (1, 2):
        lo[k] = max(lo[k], -wrp); hi[k] = min(hi[k], wrp)
    lo[0] = max(lo[0], -wyaw); hi[0] = min(hi[0], wyaw)
    for j in a.joints:                      # 安全: 目标关节须有裕量
        mg = min(float(hi[j] - lo[j]), 1e9)
        if mg <= 0.05:
            raise SystemExit(f"关节{j} 限位区间过小({mg:.3f}), 不可平滑")

    def evaluate(qc, idx):
        pn, an, _, _, _, _, _ = NS.fk_nozzle_jac(qc, pz[idx])
        tgt = np.column_stack([np.full(len(qc), wall_x - dw),
                               wall_u[idx] - by, wall_h[idx]])
        pe = np.linalg.norm(pn - tgt, axis=1)
        ax = np.arccos(np.clip(an @ a_t, -1, 1))
        return pe, ax

    qn = q.copy()
    d2_before = np.abs(np.diff(q, n=2, axis=0)).max()
    max_pe = 0.0; max_ax = 0.0; wins = []
    if a.whole:
        # 整条一起平滑: 跨拐角连续, 不产生逐行边界的"抹平平台"
        acc_idx = np.where((kind == "stroke") | (kind == "connector"))[0]
        chosen = None
        for win in (31, 25, 21, 17, 13, 11, 9, 7):
            if win <= 3 or win > len(q):
                continue
            qc = savgol_filter(q, win, 3, axis=0, mode="interp")
            qc[0] = q[0]; qc[-1] = q[-1]
            qc = np.clip(qc, lo, hi)
            pn_, an_, _, _, _, _, _ = NS.fk_nozzle_jac(qc, pz)
            tgt_ = np.column_stack([np.full(len(q), wall_x - dw),
                                    wall_u - by, wall_h])
            pe_ = np.linalg.norm(pn_ - tgt_, axis=1)[acc_idx]
            ax_ = np.arccos(np.clip(an_ @ a_t, -1, 1))[acc_idx]
            if pe_.max() <= acc_p and ax_.max() <= acc_a:
                chosen = (qc, pe_, ax_, win); break
        if chosen is None:
            raise SystemExit("[64] whole 模式无可行窗口(放宽 --accept-pos-mm)")
        qn = chosen[0]
        max_pe = float(chosen[1].max()); max_ax = float(chosen[2].max())
        wins = [chosen[3]]
    else:
        for si, idx in enumerate(segments(kind, "stroke")):
            # 扩展上下文: 行两端各借 10 个点(connector)一起平滑, 只写回行部分.
            # 避免逐行端点钉住->行末端被抹平->时间轴长爬"一卡".
            ext = np.arange(max(0, idx[0] - 10), min(len(q), idx[-1] + 11))
            off = idx[0] - ext[0]
            qs = q[ext]
            accepted = None
            for win in (25, 21, 17, 13, 11, 9, 7, 5):
                if win > len(qs) or win <= 3:
                    continue
                qc = qs.copy()
                sm = savgol_filter(qs[:, a.joints], win, 3, axis=0, mode="interp")
                qc[:, a.joints] = sm
                qc = np.clip(qc, lo, hi)
                qc_row = qc[off:off + len(idx)]
                pe, ax = evaluate(qc_row, idx)
                if pe.max() <= acc_p and ax.max() <= acc_a:
                    accepted = (qc_row, pe, ax, win); break
            if accepted is None:
                pe, ax = evaluate(q[idx], idx)
                max_pe = max(max_pe, pe.max()); max_ax = max(max_ax, ax.max())
                wins.append(0)
                continue
            qc_row, pe, ax, win = accepted
            qn[idx] = qc_row
            wins.append(win)
            max_pe = max(max_pe, pe.max()); max_ax = max(max_ax, ax.max())
    d["q"] = qn
    pn, an, pw, R, _, _, _ = NS.fk_nozzle_jac(qn, pz)
    d["nozzle_xyz"] = pn; d["rob_xyz"] = pn; d["wrist_xyz"] = pw
    d["nozzle_axis"] = an; d["hand_down_vec"] = R @ NS.E_Y
    pe_all = np.linalg.norm(pn - np.column_stack(
        [np.full(len(qn), wall_x - dw), wall_u - by, wall_h]), axis=1)
    d["pos_err"] = pe_all
    d["axis_err"] = np.arccos(np.clip(an @ a_t, -1, 1))
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "trajectory.npz"), **d)
    d2_after = np.abs(np.diff(qn, n=2, axis=0)).max()
    meta = dict(meta)
    meta["margin_joint_smooth"] = {
        "joints": a.joints, "windows": wins,
        "d2_before": float(d2_before), "d2_after": float(d2_after),
        "stroke_pos_max_mm": float(max_pe * 1000),
        "stroke_axis_max_deg": float(np.degrees(max_ax)),
    }
    json.dump(meta, open(os.path.join(out, "trajectory_meta.json"), "w",
                         encoding="utf8"), ensure_ascii=False, indent=1)
    print(f"[64] d2 {d2_before:.4f}->{d2_after:.4f} "
          f"stroke pos max {max_pe*1000:.2f}mm axis {np.degrees(max_ax):.2f}deg "
          f"windows {wins}")
    print("[64] out", out)


if __name__ == "__main__":
    main()