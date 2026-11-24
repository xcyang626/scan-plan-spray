# -*- coding: utf-8 -*-
"""加速度受限的平滑时间参数化 —— 消除关节速度突变, 保几何路径不变.

问题: 43/44 的分段 dt=max(du/speed, dq/v_max) 时间门在切换处产生速度折角,
起步/回位 min-jerk(末速0) 接恒速直线也有拼接断点 -> 关节速度突变 -> 机器人不稳.

方法: 把整条(起步+直线+回位)关节路径 q 视为一条空间曲线, 以"关节 max-范数弧长"
s 为参数, 做前向-后向 pass 求速度剖面 v(s)=ds/dt:
  - 关节速度上限 v_max (s 是 max-范数弧长, v 即最大关节速度);
  - 加速度上限 a_max: v[i+1]^2 <= v[i]^2 + 2*a_max*ds (前向),
                     v[i]^2 <= v[i+1]^2 + 2*a_max*ds (后向);
  - 喷涂段目标墙速 speed: v_target = speed*ds/du, 几何允许处恒速,
    dq/du 尖峰处自动平滑降速(不突变);
  - 起步/回位段用 approach 速度; 首末 v=0.
速度剖面连续且加速度有界 => 关节速度无突变. 只改 t_wp, q/wall 全不动.

用法:
  python3 scripts/50_smooth_time.py --plan <plan> --out <new> \
      --speed 0.08 --v-max 1.2 --a-max 6 --approach 0.6
"""
import argparse
import json
import os

import numpy as np
from scipy.signal import savgol_filter


def smooth_profile(ds, v_ceiling, a_max):
    """前向-后向 pass. ds: 段弧长(n-1); v_ceiling: 点速度上限(n). 返回 v(n)."""
    n = len(v_ceiling)
    v = np.minimum(v_ceiling.copy(), v_ceiling)
    v[0] = 0.0
    v[-1] = 0.0
    # 前向: 从静止加速, 受 a_max 与上限约束
    for i in range(n - 1):
        vmax_next = np.sqrt(v[i] ** 2 + 2.0 * a_max * ds[i])
        v[i + 1] = min(v[i + 1], vmax_next)
    # 后向: 提前减速到末端静止
    for i in range(n - 2, -1, -1):
        vmax_prev = np.sqrt(v[i + 1] ** 2 + 2.0 * a_max * ds[i])
        v[i] = min(v[i], vmax_prev)
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--speed", type=float, default=0.08, help="喷涂段(横向)目标墙速 m/s")
    ap.add_argument("--speed-v", type=float, default=None,
                    help="纵向(换行 connector)目标墙速 m/s; 默认=2*speed")
    ap.add_argument("--speed-floor", type=float, default=0.0,
                    help="横向墙速下限 m/s(0=关): 直接给 dt 封顶防行末端长爬; "
                         "纵向下限=该项*speed_v/speed")
    ap.add_argument("--v-max", type=float, default=1.2, help="关节峰值速度 rad/s")
    ap.add_argument("--a-max", type=float, default=6.0, help="关节加速度上限 rad/s^2")
    ap.add_argument("--approach", type=float, default=0.6,
                    help="起步/回位段关节速度上限 rad/s")
    ap.add_argument("--dt-min", type=float, default=0.02)
    ap.add_argument("--no-junction-stop", action="store_true",
                    help="不在起步/直线/回位接缝强制零速(默认强制, 消除拼接拐角)")
    ap.add_argument("--v-floor-frac", type=float, default=0.0,
                    help="速度下限=本地目标速度的该倍数(0=关). 几何平滑时抬底消"
                         "'一卡一卡'(曲率限速对5mm路点过敏); 代价=拐点加速度略超")
    ap.add_argument("--curv-win", type=int, default=21,
                    help="曲率估计的 savgol 窗(路点数): 大=只看宏观(拐角硬), "
                         "小=对残余抖动敏感(会减速). 拐角渐进 7~13 较均衡")
    ap.add_argument("--curv-floor-frac", type=float, default=0.0,
                    help="曲率下限=本地满速的该倍数(0=关). 防拐角 v_curv→0 长爬; "
                         "拐角以>=frac*目标 通过(换向加速度略超)")
    a = ap.parse_args()
    src = os.path.abspath(a.plan)
    out = os.path.abspath(a.out)
    if src == out:
        raise SystemExit("--out 不能等于 --plan")
    d = dict(np.load(os.path.join(src, "trajectory.npz"), allow_pickle=True))
    meta = json.load(open(os.path.join(src, "trajectory_meta.json"),
                          encoding="utf8"))
    q = d["q"].astype(float)
    u = d["wall_u"].astype(float)
    wall_h = d["wall_h"].astype(float)
    kind = d["kind"].astype(str)
    n = len(q)

    # 关节 max-范数弧长
    dq = np.abs(np.diff(q, axis=0)).max(1)          # 段弧长 ds
    du = np.abs(np.diff(u))                          # 段墙距
    dh = np.abs(np.diff(wall_h))                    # 段墙高差(纵向)
    # 点速度上限: 喷涂段按横向墙速, 换行段按纵向墙速, 其余按 approach
    is_stroke_seg = (kind[:-1] == "stroke") & (kind[1:] == "stroke")
    # 纵向类: 任一端是 connector 都算(含 stroke<->connector 边界段, 否则边界段跑飞)
    is_conn_seg = (kind[:-1] == "connector") | (kind[1:] == "connector")
    speed_v = (a.speed_v if a.speed_v is not None else 2.0 * a.speed)
    v_target = np.full(n - 1, a.approach)
    with np.errstate(divide="ignore", invalid="ignore"):
        vt = np.where(du > 1e-9, a.speed * dq / np.maximum(du, 1e-9), a.approach)
        vtv = np.where(dh > 1e-9, speed_v * dq / np.maximum(dh, 1e-9), a.approach)
    v_target[is_stroke_seg] = vt[is_stroke_seg]
    v_target[is_conn_seg] = vtv[is_conn_seg]
    v_ceiling_seg = np.minimum(v_target, a.v_max)
    # 段上限 -> 点上限(取相邻段较小值, 保守)
    v_ceiling = np.full(n, a.v_max)
    v_ceiling[:-1] = np.minimum(v_ceiling[:-1], v_ceiling_seg)
    v_ceiling[1:] = np.minimum(v_ceiling[1:], v_ceiling_seg)
    v_target_pt = v_ceiling.copy()   # 几何允许的满速(点级), 供曲率下限参考

    # 曲率限速: 关节加速度 a_j = q''(s)*v^2 + q'(s)*a_tang. 前向-后向 pass 只约束
    # 切向加速度, 曲率项 q''(s)*v^2 不受控 -> 腕部 staircase 处逐关节速度仍突变.
    # 令 v <= sqrt(a_max / max|q''(s)|) 把曲率项也压到 a_max 内.
    # 真实二阶差分曲率: np.gradient 对腕部高频 staircase 会 aliasing 低估曲率,
    # 导致曲率限速失效(加速度远超 a_max). 直接用 d2q/ds^2 捕获振荡.
    # 曲率用平滑后的 q 估计(窗21≈10cm 宏观形状): 5mm 路点的原始二阶差分把
    # 微小抖动放大成曲率1600+, v_curv≈0 会把行中刹停("一卡一卡").
    # 平滑只用于曲率估计, 真实路径 q 完全不动.
    _win = a.curv_win if a.curv_win >= 5 and n >= a.curv_win else (
        n if n % 2 == 1 else n - 1)
    q_est = (savgol_filter(q, _win, 3, axis=0, mode="interp")
             if _win >= 5 else q)
    d2q = np.abs(q_est[2:] - 2.0 * q_est[1:-1] + q_est[:-2]).max(1)  # (n-2)
    ds_local = np.maximum(0.5 * (dq[1:] + dq[:-1]), 1e-6)   # (n-2) 局部平均弧步
    curv_mid = d2q / (ds_local ** 2)
    curv = np.zeros(n)
    if len(curv_mid):
        curv[1:-1] = curv_mid
        curv[0] = curv_mid[0]; curv[-1] = curv_mid[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        v_curv = np.where(curv > 1e-9,
                          np.sqrt(a.a_max / np.maximum(curv, 1e-9)), a.v_max)
    # 曲率下限: 拐角 v_curv→0 会让 dt 爆到秒级(长爬"一卡"). 抬到目标的 frac,
    # 拐角以 >=frac*目标 通过(换向加速度略超, 用户授权连续性优先).
    if a.curv_floor_frac > 0:
        v_curv = np.maximum(v_curv, a.curv_floor_frac * v_target_pt)
    v_ceiling = np.minimum(v_ceiling, np.minimum(v_curv, a.v_max))
    # 速度下限: 曲率限速对 5mm 路点极敏感(轻微 d2 就 v_curv≈0), 会把行中刹停
    # 造成"一卡一卡". 几何已平滑时用 v_floor_frac 抬底(相对本地目标速度),
    # 保证喷涂连续; 代价是拐点加速度略超 a_max(用户授权: 连续性优先).
    if a.v_floor_frac > 0:
        _floor = np.zeros(n)
        _floor[:-1] = np.maximum(_floor[:-1], a.v_floor_frac * v_target)
        _floor[1:] = np.maximum(_floor[1:], a.v_floor_frac * v_target)
        _floor = np.minimum(_floor, a.v_max)
        v_ceiling = np.maximum(v_ceiling, _floor)

    # 接缝强制零速: 只在新段首点归零(单点), 让方向变化发生在零速处,
    # 消除拼接拐角的速度突变; 不能相邻两点同时归零(中间段会失速)
    junctions = []
    if not a.no_junction_stop:
        for ka, kb in (("start", "stroke"), ("stroke", "return"),
                       ("start", "return")):
            jj = np.where((kind[:-1] == ka) & (kind[1:] == kb))[0]
            for j in jj:
                junctions.append(int(j) + 1)
        for j in set(junctions):
            v_ceiling[j] = 0.0

    v = smooth_profile(dq, v_ceiling, a.a_max)
    # 积分时间: dt = 2*ds/(v_i+v_{i+1})
    vsum = v[:-1] + v[1:]
    dt = np.where(vsum > 1e-9, 2.0 * dq / np.maximum(vsum, 1e-9), a.dt_min)
    dt = np.maximum(dt, a.dt_min)
    # 墙速下限: 直接按墙距给 dt 封顶(不依赖 dq). 强 savgol 会把行末端抹平,
    # dq≈0 时 dt 爆到秒级(长爬"一卡"). 封顶保证横向>=speed_floor、纵向>=其倍数.
    # 代价: 该段关节加速度略超 a_max(连续性优先, 用户授权).
    if a.speed_floor > 0:
        _cap = np.full(n - 1, np.inf)
        _vf = a.speed_floor * ((a.speed_v / a.speed) if a.speed_v else 2.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            _cap[is_stroke_seg] = np.where(
                du[is_stroke_seg] > 1e-9,
                du[is_stroke_seg] / a.speed_floor, np.inf)
            _cap[is_conn_seg] = np.where(
                dh[is_conn_seg] > 1e-9, dh[is_conn_seg] / _vf, np.inf)
        dt = np.minimum(dt, _cap)
        dt = np.maximum(dt, a.dt_min)
    t_new = np.concatenate([[0.0], np.cumsum(dt)])
    d["t_wp"] = t_new

    # 指标
    vj = np.diff(q, axis=0) / dt[:, None]           # 关节速度
    aj = np.diff(vj, axis=0) / dt[1:, None]         # 关节加速度
    dv = np.abs(np.diff(vj, axis=0)).max()          # 速度突变
    stroke_mask = kind == "stroke"
    si = np.where(stroke_mask)[0]
    vw = du / dt
    vw_stroke = vw[is_stroke_seg]
    vwh = dh / dt
    vw_conn = vwh[is_conn_seg]

    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "trajectory.npz"), **d)
    meta = dict(meta)
    meta["duration_s"] = float(t_new[-1])
    meta["smooth_time"] = {
        "method": "accel_limited_forward_backward",
        "speed_mps": a.speed, "speed_v_mps": speed_v,
        "v_max_rad_s": a.v_max,
        "a_max_rad_s2": a.a_max, "approach_rad_s": a.approach,
        "joint_vel_max_rad_s": float(np.abs(vj).max()),
        "joint_vel_jump_max_rad_s": float(dv),
        "joint_accel_max_rad_s2": float(np.abs(aj).max()),
        "wall_speed_stroke_min_mps": float(vw_stroke.min()) if len(vw_stroke) else 0,
        "wall_speed_stroke_max_mps": float(vw_stroke.max()) if len(vw_stroke) else 0,
        "wall_speed_stroke_mean_mps": float(vw_stroke.mean()) if len(vw_stroke) else 0,
        "wall_speed_conn_mean_mps": float(vw_conn.mean()) if len(vw_conn) else 0,
        "wall_speed_conn_min_mps": float(vw_conn.min()) if len(vw_conn) else 0,
        "path_unchanged": True,
    }
    json.dump(meta, open(os.path.join(out, "trajectory_meta.json"), "w",
                         encoding="utf8"), ensure_ascii=False, indent=1)
    print(f"[50] {n} 点, 时长 {t_new[-1]:.2f}s")
    print(f"  关节速度 max {np.abs(vj).max():.3f} rad/s | "
          f"速度突变 max {dv:.4f} rad/s | 加速度 max {np.abs(aj).max():.2f} rad/s^2")
    if len(vw_stroke):
        print(f"  喷涂段墙速 {vw_stroke.min():.4f}~{vw_stroke.max():.4f} "
              f"(mean {vw_stroke.mean():.4f}) m/s")
    if len(vw_conn):
        print(f"  纵向段墙速 {vw_conn.min():.4f}~{vw_conn.max():.4f} "
              f"(mean {vw_conn.mean():.4f}) m/s")
    print("[50] out", out)


if __name__ == "__main__":
    main()
