# -*- coding: utf-8 -*-
"""步骤14: 多工位全覆盖规划(2026-10-15 旁路新增; 当日 V3 无缝定稿; 21 V4 自适应).

把"双工位接力"推广为 N 工位, 目标 = **尽量少的点位喷完一整面点云墙**(用户
2026-10-15 定稿): 条带**无缝拼接**、每站喷**自己条带的宽度**(带宽独立贴合,
不重叠; 防缝是以后出了问题再考虑的事), 单站宽度 >= 0.30m。

V4(2026-10-21, 2m 测试墙踩坑后):
  1. 干净步距 —— 条带宽/步距向下取整到 cm(0.3959 -> 0.39), 末条带吸收墙宽
     余数并钉在墙端(并集严格=整墙, 完全刚好覆盖); 尾条 <10cm 均摊到末两站。
  2. 自适应重划 —— 阶段A 整墙探测的最大等宽带 ≠ 阶段B 首站实喷带宽(不平移
     不变: 墙缘钳制/行集/角度档分配不同), --update 校验超限时不再报错, 而是
     用实喷带宽重划条带写回 plan(converged=False), 调用方按新首站带重跑 03
     再校验, 1~2 轮收敛。

    w_max = 最大等宽带(阶段A 整墙求得)
    s     = floor_cm(w_max)      干净步距(cm 整数)
    N     = ceil(W / s)          最少站数(无缝下的数学下界)
    首站规划带 = 条带±0.045 外扩(补偿 03 两端内收 0.04+5mm), 实喷≈条带宽

站 i 条带 [U0+(i-1)s, U0+i·s]; 执行 = 同一动作 + 每站左移 s
(runner walk_list 兼容逐站步距)。障碍(窗洞/凸条)在行内由 03/11 口径处理,
条带划分以整墙 wall_u 为准。

用法(isaaclab 解释器, 站点自动调用):
  python 14_multi_station_plan.py --run <run_dir> [--smin 0.30] [--fig-only] [--update]
输入: <run>/cfg.json + trajectory_meta.json (+ cloud_report.json, 有则画点云背景)
输出: <run>/multi_station_plan.json + fig_multi_station.png(全景规划图)
"""
import os, sys, json, math, argparse
import importlib.util

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

STRIP_COLORS = ["#2f6fdb", "#e07b2a", "#2fa36b", "#c23a7a", "#8a6ad2",
                "#0f9bb0", "#b0922e", "#d24f4f", "#5f8f3a", "#7a5fd0",
                "#35bfc0", "#c46a2e"]

# 实机 relay(exec/groot_daemon.py)接受的步距区间: 0.05 < d < 1.5
STEP_MIN, STEP_MAX = 0.05, 1.5


def _band_pair(su, name):
    """[u0,u1] 校验: 必须是两个数字, 否则给清晰报错(不要抛裸 TypeError)."""
    if su is None:
        raise ValueError(f"{name} 缺失 —— 需要 [u0,u1] 两个数字")
    try:
        lo, hi = float(su[0]), float(su[1])
    except (TypeError, IndexError, KeyError, ValueError):
        raise ValueError(f"{name} 格式不对: {su!r} —— 需要 [u0,u1] 两个数字")
    return lo, hi


def _check_step(d, what="步距"):
    """步距范围校验(实机 relay 口径: 0.05 < d < 1.5)."""
    if not (STEP_MIN < d < STEP_MAX):
        raise ValueError(
            f"{what} {d:.3f}m 超出实机允许区间 ({STEP_MIN}~{STEP_MAX}m; "
            f"exec/groot_daemon.py 拒绝该步距) —— 请检查墙宽与站数划分")
    return d


def _load_json(path):
    with open(path, encoding="utf8") as f:
        return json.load(f)


def _save_json(path, obj):
    with open(path, "w", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def _load_cloud_pts(cloud_path):
    """借 11_cloud_scan 的加载器读点云(支持 ply/pcd 等); 失败返回 None."""
    try:
        spec = importlib.util.spec_from_file_location(
            "C11", os.path.join(BASE, "scripts", "11_cloud_scan.py"))
        c11 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(c11)
        return c11.load_cloud(cloud_path)
    except Exception:
        return None


def _floor_cm(x):
    """向下取整到厘米(2 位小数): 带宽上限落在干净数上(0.4837 -> 0.48)."""
    return math.floor(float(x) * 100 + 1e-9) / 100.0


def _ceil_cm(x):
    """向上取整到厘米(2 位小数): 步距落在干净数上(0.3959 -> 0.40)."""
    return math.ceil(float(x) * 100 - 1e-9) / 100.0


def plan_strips(wall_u, w_band, s_min=0.30):
    """无缝条带划分(V4 2026-10-21: 干净步距 + 尾条贴合墙端).

    模型: 整墙 [U0,U1] 切成 N 段互不重叠条带, 并集恰为整墙(完全刚好覆盖):
      s_cap = floor_cm(w_max)   带宽上限(干净 cm 数)
      N     = ceil(W / s_cap)   最少站数(无缝下的数学下界)
      s     = min(ceil_cm(W/N), s_cap)
              均分向上取整到 cm: 步距干净(2 位小数)且 >= 均分 -> 末条带
              = 墙宽余数, 比主步距略短(墙宽本身不是 cm 整数倍, 尾巴钉在墙端)
    执行模型是"同一动作 + 每站左移 s", 动作宽 ≈ 条带+0.01: 各站条带必须都
    贴近动作带宽 —— 不能用"少数宽站 + 多数窄站"的划分(窄站会被宽动作重喷,
    2026-10-21 2m 墙实测 0.48+0.27×2 会重喷 ~0.2m, 已否)。
    主步距 s >= 0.30(用户下限); 末条带是墙宽余数, 允许比 s_min 短(它是墙的
    尾巴不是选择)。返回 (N, steps[], stations[])。"""
    if wall_u is None:
        raise ValueError("墙范围 wall_u 缺失 —— 请重新上传点云跑 11_cloud_scan.py")
    try:
        u0, u1 = float(wall_u[0]), float(wall_u[1])
    except (TypeError, IndexError, KeyError, ValueError):
        raise ValueError(f"墙范围 wall_u 格式不对: {wall_u!r} —— 需要 [u0,u1] 两个数字")
    W = u1 - u0
    if W <= 0:
        raise ValueError(f"墙宽异常: wall_u=[{u0:.3f},{u1:.3f}] 宽 {W:.3f}m <= 0 —— "
                         f"请检查点云/11_cloud_scan 的墙面范围")
    if w_band is None:
        raise ValueError("最大等宽带缺失 —— 03 未成功或 trajectory_meta 无 "
                         "uniform_stroke_u")
    w_band = float(w_band)
    if not (w_band > 0):
        raise ValueError(f"最大等宽带异常: {w_band:.3f}m <= 0 —— 03 未成功或 "
                         f"trajectory_meta 的 uniform_stroke_u 不对, 请重跑 03")
    s_cap = _floor_cm(w_band)
    if W <= s_cap + 1e-9:                    # 单站覆盖
        steps = [round(W, 4)]
    else:
        if s_cap < s_min - 1e-9:
            raise ValueError(
                f"无缝划分无解: 墙宽 {W:.3f}m 按干净步距 {s_cap:.2f}m(最大带宽 "
                f"{w_band:.3f}m 取整到 cm) 需 {math.ceil(W / s_cap)} 站, 单站 "
                f"{s_cap:.2f}m < 最小 {s_min}m —— 请上传更宽的墙, 或放宽腰限增大"
                f"带宽(当前该墙宽下无缝与单站>= {s_min} 不可兼得)")
        n = max(2, math.ceil(W / s_cap - 1e-9))
        s = min(_ceil_cm(W / n), s_cap)      # >= 均分: 末条比主步距短而非长
        last = W - s * (n - 1)
        if last < 0.05:                      # 病态小墙兜底: 放弃取整, 精确均分
            s = W / n
            steps = [round(s, 4)] * (n - 1) + [round(W - s * (n - 1), 4)]
        else:
            steps = [round(s, 4)] * (n - 1) + [round(last, 4)]
    if min(steps) < 0.10 - 5e-3:
        raise ValueError(f"条带宽 {min(steps):.3f}m 过窄(<0.10m) —— "
                         f"请检查墙宽/带宽输入")
    for d in steps:                      # 实机 relay 步距区间保护
        _check_step(d, "条带宽度(=逐站步距)")
    stations, acc = [], float(u0)
    for i, d in enumerate(steps):
        # 末条带终点钉在墙端 U1: 并集严格 = [U0,U1], 覆盖不多不少
        hi = round(u1, 4) if i == len(steps) - 1 else round(acc + d, 4)
        stations.append(dict(
            idx=i + 1,
            strip=[round(acc, 4), hi],             # 该站喷涂范围=条带(墙 u 坐标)
            center=round((acc + hi) / 2, 4)))
        acc = hi
    return len(steps), steps, stations


def _build_plan(robot, wall_u, steps, stations, w_probe, s_min, converged,
                first_band_actual=None):
    """统一组装 plan 字段(阶段A 初划与自适应重划共用, 字段口径一致).

    带宽贴合(V3 用户定稿: 每站喷自己条带的宽度, 不重叠不防缝):
    首站规划带 = 条带±0.045 外扩(补偿 03 两端内收 0.04 + 5mm 数值余量),
    03 内收后实喷 ≈ 条带宽 —— 全景图条带宽 = 之字形图带宽, 两图一致。
    converged: False=待阶段B 校验(或刚重划待重跑); True=实喷带宽已贴合条带。"""
    u0, u1 = float(wall_u[0]), float(wall_u[1])
    s0 = stations[0]["strip"]
    n = len(steps)
    if converged and first_band_actual:
        wa = first_band_actual[1] - first_band_actual[0]
        note = (f"最少 {n} 站无缝覆盖整墙 {round(u1 - u0, 3)}m: 主步距 {steps[0]:.2f}m"
                f"(带宽独立贴合, 首站实喷 {wa:.3f}m, 不重叠; 末条 {steps[-1]:.3f}m "
                f"贴合墙端; 防缝后续按需引入)")
    else:
        note = (f"最少 {n} 站无缝覆盖整墙 {round(u1 - u0, 3)}m: 主步距 {steps[0]:.2f}m"
                f"(带宽独立贴合, 待阶段B 实喷校验; 末条 {steps[-1]:.3f}m 贴合墙端; "
                f"防缝后续按需引入)")
    plan = dict(
        mode="multi-station-fullcover", robot=robot,
        wall_u=[round(u0, 4), round(u1, 4)],
        wall_width=round(u1 - u0, 4),
        band_width=round(w_probe, 4),          # 本轮依据的带宽(阶段A 探测/阶段B 实喷)
        n_stations=n, steps=[round(s, 4) for s in steps],
        step_s=round(max(steps), 4), s_min=s_min,
        converged=bool(converged),
        first_plan_band=[round(s0[0] - 0.045, 4), round(s0[1] + 0.045, 4)],
        stations=stations,
        exec_hint=dict(stations=n, walk_list=[round(s, 4) for s in steps[:-1]],
                       # 首站条带(与 stations[0]["strip"] 同口径; 不再写阶段A的
                       # 整墙等宽带 —— 未跑 --update 时消费端拿到的必须是首站带)
                       band=[round(s0[0], 4), round(s0[1], 4)],
                       used_by="仿真+实机(10_station_app.py 的多工位触发都消费本文件)"),
        note=note)
    if first_band_actual:
        plan["first_band_actual"] = [round(v, 4) for v in first_band_actual]
    return plan


def make_plan(run_dir, s_min=0.30):
    cfg = _load_json(os.path.join(run_dir, "cfg.json"))
    meta = _load_json(os.path.join(run_dir, "trajectory_meta.json"))
    su = meta.get("uniform_stroke_u") or meta.get("stroke_u")
    if not su:
        raise ValueError("trajectory_meta 缺 uniform_stroke_u —— 先跑 03")
    su_lo, su_hi = _band_pair(su, "trajectory_meta.uniform_stroke_u")
    w_band = su_hi - su_lo
    if not (w_band > 0):
        raise ValueError(f"最大等宽带异常: uniform_stroke_u=[{su_lo:.3f},{su_hi:.3f}] "
                         f"宽 {w_band:.3f}m <= 0 —— 请重跑 03")
    # 墙范围: 有点云用整墙 wall_u(多工位覆盖对象=完整点云)
    rep_p = os.path.join(run_dir, "cloud_report.json")
    if not (os.path.exists(rep_p) and cfg.get("cloud")):
        raise ValueError("多工位全覆盖需要点云(wall_u) —— 请上传点云后重新规划")
    rep = _load_json(rep_p)
    wall_u = rep.get("wall_u") or rep.get("stroke_u")
    if wall_u is None:
        raise ValueError("cloud_report.json 缺 wall_u/stroke_u(整墙横向范围) —— "
                         "请重新上传点云跑 11_cloud_scan.py")
    n, steps, stations = plan_strips(wall_u, w_band, s_min=s_min)
    plan = _build_plan(cfg.get("robot"), wall_u, steps, stations,
                       w_probe=w_band, s_min=s_min, converged=False)
    _save_json(os.path.join(run_dir, "multi_station_plan.json"), plan)
    return plan


def _load_stroke_path(run_dir):
    """读首站之字形走线(wall_path.csv): 返回 [(u,h,kind), ...] 按 seq 保序."""
    p = os.path.join(run_dir, "wall_path.csv")
    if not os.path.exists(p):
        return None
    import csv as _csv
    try:
        with open(p, encoding="utf8") as f:
            rows = list(_csv.DictReader(f))
        return [(float(r["u_m"]), float(r["h_m"]), r["kind"]) for r in rows]
    except Exception:
        return None


def _plot_zigzags(ax, plan, path, h_top):
    """把首站之字形按执行形态平移复制到每个条带(站 k = 首站轨迹 + 累计步距).

    绿实线=喷涂走线(stroke), 淡黄细线=换行/过渡连接段 —— 每站怎么喷一眼可见。"""
    if not path:
        return False
    # 按 kind 连续性切段(相邻点连线; stroke 段与连接段分开画)
    segs, cur = [], [path[0]]
    for a, b in zip(path, path[1:]):
        if a[2] == b[2]:
            cur.append(b)
        else:
            segs.append(cur)
            cur = [b]
    segs.append(cur)
    base0 = plan["stations"][0]["strip"][0]
    # 平移偏移 = walk_list 累计(执行真相: 末站动作右缘钉在墙端)。旧版按条带位置
    # 平移, 末条带(墙宽余数)比动作窄时之字线会戳出右墙界(2026-10-21 实测 5.5cm)。
    _wl = plan.get("exec_hint", {}).get("walk_list") or []
    offs, acc = [0.0], 0.0
    for d in _wl:
        acc += float(d)
        offs.append(acc)
    while len(offs) < len(plan["stations"]):        # walk_list 缺席的旧产物兜底
        offs.append(plan["stations"][len(offs)]["strip"][0] - base0)
    for st, off in zip(plan["stations"], offs):
        for seg in segs:
            xs = [p[0] + off for p in seg]
            hs = [p[1] for p in seg]
            if seg[0][2] == "stroke":
                ax.plot(xs, hs, color="#1d9e52", lw=1.1, alpha=0.9, zorder=4)
            else:
                ax.plot(xs, hs, color="#d9b23c", lw=0.6, alpha=0.45, zorder=3)
    return True


def plot_plan(run_dir, plan):
    """全景规划图入口: V5 逐站贴合计划走 plot_plan_v5(每站自己的之字形),
    旧等分计划走原逻辑(首站轨迹平移复制)。"""
    if plan.get("mode") == "multi-station-fullcover-v5":
        return plot_plan_v5(run_dir, plan)
    cfg = _load_json(os.path.join(run_dir, "cfg.json"))
    from common import setup_cn_font
    setup_cn_font()
    u0, u1 = plan["wall_u"]
    pts = _load_cloud_pts(cfg["cloud"]) if cfg.get("cloud") else None
    if pts is not None and len(pts) == 0:
        pts = None                      # 空点云等同未提供, 避免下面 h_top 引用未赋值的 p
    fig, ax = plt.subplots(figsize=(13, 5.2), dpi=110)
    if pts is not None and len(pts):
        sel = np.random.default_rng(0).choice(len(pts),
                                              min(len(pts), 20000), replace=False)
        p = np.asarray(pts)[sel]
        ax.scatter(p[:, 1], p[:, 2], s=0.6, c="#9fb6d8", alpha=0.35, lw=0,
                   label=f"点云 ({len(pts)} 点)")
    h_top = 2.0 if pts is None else min(2.0, float(np.percentile(p[:, 2], 99)) + 0.1)
    h_bot = 0.0
    # 条带: 名义边界竖线 + 着色带 + 站号
    for st in plan["stations"]:
        lo, hi = st["strip"]
        c = STRIP_COLORS[(st["idx"] - 1) % len(STRIP_COLORS)]
        ax.axvspan(lo, hi, color=c, alpha=0.14, lw=0)
        ax.axvline(lo, color=c, lw=1.0, ls="--", alpha=0.55)
        ax.text((lo + hi) / 2, h_top * 0.955, f"站{st['idx']}",
                ha="center", va="top", fontsize=12, color=c, fontweight="bold")
        ax.text((lo + hi) / 2, h_top * 0.905,
                f"{hi - lo:.2f}m", ha="center", va="top", fontsize=8.5, color=c)
    ax.axvline(u1, color=STRIP_COLORS[(plan["n_stations"] - 1) % len(STRIP_COLORS)],
               lw=1.0, ls="--", alpha=0.55)
    # 各站之字形走线(执行真实形态: 首站轨迹平移复制; 绿=喷涂行, 淡黄=换行连接)
    _has_zz = _plot_zigzags(ax, plan, _load_stroke_path(run_dir), h_top)
    # 障碍框(11 检出)
    rep_p = os.path.join(run_dir, "cloud_report.json")
    if os.path.exists(rep_p):
        rep = _load_json(rep_p)
        for o in rep.get("obstacles", []):
            ou, oh = o["u"], o["h"]
            ax.add_patch(plt.Rectangle((ou[0], oh[0]), ou[1] - ou[0], oh[1] - oh[0],
                                       fill=False, ec="#e5484d", lw=1.2, ls=":"))
    # 走位箭头链(墙脚下方): 站中心 → 下一站中心
    yw = -0.16
    for a, b in zip(plan["stations"], plan["stations"][1:]):
        ax.annotate("", xy=(b["center"], yw), xytext=(a["center"], yw),
                    arrowprops=dict(arrowstyle="-|>", color="#0d99f2", lw=2.0))
    ax.scatter([st["center"] for st in plan["stations"]],
               [yw] * len(plan["stations"]), marker="s", s=46, c="#0d99f2",
               zorder=5)
    ax.text(plan["stations"][0]["center"], yw - 0.10,
            f"机器人走位: 站1 → 每站喷完左移(步距=条带宽) → 站{plan['n_stations']}",
            ha="left", fontsize=10, color="#0d99f2")
    ax.set_xlim(u0 - 0.25, u1 + 0.25)
    ax.set_ylim(-0.42, h_top * 1.02)
    ax.set_xlabel("墙面横向 u (m)")
    ax.set_ylabel("高度 h (m)")
    ax.set_title(f"多工位全覆盖规划 — 最少 {plan['n_stations']} 站无缝覆盖整墙 "
                 f"{plan['wall_width']:.2f}m (每站喷自己条带 "
                 f"{min(plan['steps']):.2f}~{max(plan['steps']):.2f}m, 带宽独立贴合, "
                 f"单站≥{plan.get('s_min', 0.30)}m, 不重叠)")
    ax.grid(alpha=0.18, lw=0.4)
    # 完整图例: 图上每个视觉元素都要有对应项(条带/之字形/连接线/障碍/点云)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    _handles = [Patch(facecolor="#7f9cc9", alpha=0.25, label="工位条带(每站喷涂范围)"),
                Line2D([], [], color="#1d9e52", lw=1.6, label="喷涂之字形走线"),
                Line2D([], [], color="#d9b23c", lw=1.0, alpha=0.7, label="换行/过渡连接段"),
                Line2D([], [], color="#e5484d", lw=1.2, ls=":", label="点云检出障碍")]
    if pts is not None and len(pts):
        _handles.append(Line2D([], [], marker=".", ls="", color="#9fb6d8",
                               alpha=0.6, label=f"点云 ({len(pts)} 点)"))
    ax.legend(handles=_handles, loc="lower right", fontsize=9, framealpha=0.9)
    out = os.path.join(run_dir, "fig_multi_station.png")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print("[预览]", out)
    return out


def plot_plan_v5(run_dir, plan):
    """V5 全景规划图: 各站条带 + **各站自己的**之字形走线。

    每站的 03 在同一墙面 u 坐标系里各自求解, stations/<k>/wall_path.csv 的 u
    就是绝对位置 —— 原位绘制, 不再"首站轨迹平移复制"(V4 及以前)。"""
    cfg = _load_json(os.path.join(run_dir, "cfg.json"))
    from common import setup_cn_font
    setup_cn_font()
    u0, u1 = plan["wall_u"]
    pts = _load_cloud_pts(cfg["cloud"]) if cfg.get("cloud") else None
    if pts is not None and len(pts) == 0:
        pts = None
    fig, ax = plt.subplots(figsize=(13, 5.2), dpi=110)
    if pts is not None and len(pts):
        sel = np.random.default_rng(0).choice(len(pts),
                                              min(len(pts), 20000), replace=False)
        p = np.asarray(pts)[sel]
        ax.scatter(p[:, 1], p[:, 2], s=0.6, c="#9fb6d8", alpha=0.35, lw=0,
                   label=f"点云 ({len(pts)} 点)")
    h_top = 2.0 if pts is None else min(2.0, float(np.percentile(p[:, 2], 99)) + 0.1)
    # 条带: 名义边界竖线 + 着色带 + 站号/带宽(各站不同宽)
    for st in plan["stations"]:
        lo, hi = st["strip"]
        c = STRIP_COLORS[(st["idx"] - 1) % len(STRIP_COLORS)]
        ax.axvspan(lo, hi, color=c, alpha=0.14, lw=0)
        ax.axvline(lo, color=c, lw=1.0, ls="--", alpha=0.55)
        ax.text((lo + hi) / 2, h_top * 0.955, f"站{st['idx']}",
                ha="center", va="top", fontsize=12, color=c, fontweight="bold")
        ax.text((lo + hi) / 2, h_top * 0.905,
                f"{hi - lo:.2f}m", ha="center", va="top", fontsize=8.5, color=c)
    ax.axvline(u1, color=STRIP_COLORS[(plan["n_stations"] - 1) % len(STRIP_COLORS)],
               lw=1.0, ls="--", alpha=0.55)
    # 各站自己的之字形走线(绝对 u 原位绘制; 绿=喷涂行, 淡黄=换行连接)
    _n_zz = 0
    for st in plan["stations"]:
        path = _load_stroke_path(st.get("dir") or os.path.join(
            run_dir, "stations", str(st["idx"])))
        if not path:
            continue
        _n_zz += 1
        segs, cur = [], [path[0]]
        for a, b in zip(path, path[1:]):
            if a[2] == b[2]:
                cur.append(b)
            else:
                segs.append(cur)
                cur = [b]
        segs.append(cur)
        for seg in segs:
            xs = [q[0] for q in seg]
            hs = [q[1] for q in seg]
            if seg[0][2] == "stroke":
                ax.plot(xs, hs, color="#1d9e52", lw=1.1, alpha=0.9, zorder=4)
            else:
                ax.plot(xs, hs, color="#d9b23c", lw=0.6, alpha=0.45, zorder=3)
    # 障碍框(11 检出)
    rep_p = os.path.join(run_dir, "cloud_report.json")
    if os.path.exists(rep_p):
        rep = _load_json(rep_p)
        for o in rep.get("obstacles", []):
            ou, oh = o["u"], o["h"]
            ax.add_patch(plt.Rectangle((ou[0], oh[0]), ou[1] - ou[0], oh[1] - oh[0],
                                       fill=False, ec="#e5484d", lw=1.2, ls=":"))
    # 走位箭头链(墙脚下方): 站位(=该站 u_robot) → 下一站站位
    yw = -0.16
    for a, b in zip(plan["stations"], plan["stations"][1:]):
        ax.annotate("", xy=(b.get("u_robot", b["center"]), yw),
                    xytext=(a.get("u_robot", a["center"]), yw),
                    arrowprops=dict(arrowstyle="-|>", color="#0d99f2", lw=2.0))
    ax.scatter([st.get("u_robot", st["center"]) for st in plan["stations"]],
               [yw] * len(plan["stations"]), marker="s", s=46, c="#0d99f2",
               zorder=5)
    ax.text(plan["stations"][0].get("u_robot", plan["stations"][0]["center"]),
            yw - 0.10,
            f"机器人走位: 站1 → 每站喷完左移(步距=相邻站位差) → 站{plan['n_stations']}",
            ha="left", fontsize=10, color="#0d99f2")
    ax.set_xlim(u0 - 0.25, u1 + 0.25)
    ax.set_ylim(-0.42, h_top * 1.02)
    ax.set_xlabel("墙面横向 u (m)")
    ax.set_ylabel("高度 h (m)")
    ax.set_title(f"多工位全覆盖规划 V5 逐站贴合 — {plan['n_stations']} 站恰好覆盖整墙 "
                 f"{plan['wall_width']:.2f}m (各站条带宽 "
                 f"{min(plan['steps']):.2f}~{max(plan['steps']):.2f}m 逐站各自求解, "
                 f"每站自己的之字形轨迹)")
    ax.grid(alpha=0.18, lw=0.4)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    _handles = [Patch(facecolor="#7f9cc9", alpha=0.25, label="工位条带(各站宽度不同)"),
                Line2D([], [], color="#1d9e52", lw=1.6, label="喷涂之字形走线(逐站各自)"),
                Line2D([], [], color="#d9b23c", lw=1.0, alpha=0.7, label="换行/过渡连接段"),
                Line2D([], [], color="#e5484d", lw=1.2, ls=":", label="点云检出障碍")]
    if pts is not None and len(pts):
        _handles.append(Line2D([], [], marker=".", ls="", color="#9fb6d8",
                               alpha=0.6, label=f"点云 ({len(pts)} 点)"))
    ax.legend(handles=_handles, loc="lower right", fontsize=9, framealpha=0.9)
    out = os.path.join(run_dir, "fig_multi_station.png")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print(f"[预览] {out} (逐站走线 {_n_zz}/{plan['n_stations']} 站)")
    return out


def _readjust(plan, run_dir, w_eff, s_min, why):
    """自适应重划: 以 w_eff 为带宽上限重新划分条带并写回 plan(converged=False).

    调用方(工作站 10_station_app)按新 first_plan_band 重跑 03 后再来 --update;
    重划步距无变化(无法继续收敛)时抛错 —— 这是真正的失败, 得请人放宽腰限/
    调整站位/降低 h_top。"""
    s0 = float(plan["steps"][0])
    if not (w_eff > 0.05):
        raise ValueError(f"重划带宽异常: {w_eff:.3f}m —— {why}")
    n2, steps2, stations2 = plan_strips(plan["wall_u"], w_eff, s_min=s_min)
    if abs(float(steps2[0]) - s0) < 5e-3:
        raise ValueError(f"{why}; 且重划步距 {steps2[0]:.2f}m 与当前 {s0:.2f}m "
                         f"无变化(无法继续收敛) —— 请放宽腰限/调整站位/降低 "
                         f"h_top 后重试")
    plan = _build_plan(plan.get("robot"), plan["wall_u"], steps2, stations2,
                       w_probe=w_eff, s_min=s_min, converged=False)
    _save_json(os.path.join(run_dir, "multi_station_plan.json"), plan)
    print(f"[多工位·自适应重划] {why} -> 重划 {n2} 站(主步距 {steps2[0]:.2f}m, "
          f"末条 {steps2[-1]:.3f}m 贴合墙端); 请用 first_plan_band="
          f"{plan['first_plan_band']} 重跑 03 后再 --update")
    return plan


def _walks_close_on_wall(u1, c1, w_act, n):
    """收敛终版的逐站步距: 首站动作固定(中心 c1 宽 w_act), N 个动作逐站左移,
    末站动作右缘恰好钉在墙端 U1 —— 墙内完全覆盖, 不向墙外多喷一枪。

    旧版步距=条带宽(steps[:-1]): 末条带是墙宽余数比动作窄, 末站动作会冲出
    墙端(2026-10-21 2m 墙实测: 5 站×0.49 超出 21.5cm, 7 站×0.30 超出 5.5cm,
    全景图上之字行走线戳出右墙界)。步距尽量取整到 cm(好读好走), 末一步吸收
    取整余数做闭合; 相邻动作重叠 = w_act - 步距(设计防缝余量在内)。"""
    if n <= 1:
        return []
    D = float(u1) - (c1 + w_act / 2)          # 需要的总位移: 首动作右缘 -> 墙端
    if D <= 0.05:
        raise ValueError(f"首站动作右缘 {c1 + w_act / 2:.3f}m 已贴/过墙端 "
                         f"{float(u1):.3f}m(余量 {D:.3f}m) —— 请检查条带划分/墙面范围")
    t = D / (n - 1)
    walks = [round(t, 2)] * (n - 2)           # 取整到 cm 的主步距
    last = round(D - sum(walks), 4)           # 末步闭合: 末动作右缘 = U1
    if abs(last - t) > 0.05:                  # 取整把末步挤歪 -> 精确均分兜底
        walks = [round(t, 4)] * (n - 2)
        last = round(D - sum(walks), 4)
    walks.append(last)
    for d in walks:
        _check_step(d, "逐站步距")
    return walks


def update_after_strip_run(run_dir, s_min=0.30, tol=0.0125):
    """阶段B(首站条带贴合重跑 03)之后: 校验实喷带宽与条带一致, 不一致则自适应重划.

    V4(2026-10-21): 旧版在偏差超限时直接报错 —— 2m 墙实测必炸(阶段A 整墙探测
    0.48m vs 阶段B 首站实喷 0.30m, 差 9.6cm)。根因: 最大等宽带不平移不变
    (整墙探测在墙中心、首站带贴墙缘被请求带钳制, 行集/角度档分配都不同),
    叠加工作站等宽闭环 -3cm 一刀切收紧放大偏差。现改为: 偏差超限 -> 用实喷
    带宽 w_actual 重划条带(干净 cm 步距)写回 plan 并置 converged=False,
    调用方(工作站 10_station_app)按新 first_plan_band 重跑 03 再来校验;
    新条带下实喷带被钳在条带±5mm, 通常 1~2 轮收敛。

    无缝模型: 条带外扩 0.045/边, 03 两端内收 0.04/边 -> 设计上实喷带比条带宽
    +0.010m(每边 +0.005); 再叠加 03 把带边界 round 到 3 位小数(<=0.001m).
    故判据取 0.0125(设计余量 + 舍入 + 少量裕度), 用 0.010 会有一半的合法结果
    落在公差外被判失败。

    中心位置判据(2026-10-20 加): 只比宽度不够 —— 阶段A(整墙)与阶段B(首站带)
    的 u 系不同(03 按请求带重锚), 阶段B 方案若喷到墙上别处(甚至墙外)而宽度
    恰好对上, 宽度校验照样放行, 无缝拼接直接报废。故收敛轮再比中心: 偏差
    超过容差(条带宽的 5%, 且不超过 5cm)报错, 并给出实际中心与期望中心
    (重划轮不校验中心 —— 那一轮的 03 带还是旧条带的, 中心必然偏)。"""
    plan = _load_json(os.path.join(run_dir, "multi_station_plan.json"))
    meta = _load_json(os.path.join(run_dir, "trajectory_meta.json"))
    su = meta.get("uniform_stroke_u") or meta.get("stroke_u")
    if not su:
        raise ValueError(f"{run_dir}/trajectory_meta.json 缺 uniform_stroke_u/stroke_u, "
                         f"无法校验首站实喷带宽 —— 请先跑完 03")
    su_lo, su_hi = _band_pair(su, "trajectory_meta.uniform_stroke_u")
    w2 = su_hi - su_lo
    s0 = float(plan["steps"][0])           # 主步距(末条=墙宽余数, 不作校验基准)
    wall_u = plan["wall_u"]
    if abs(w2 - s0) > tol:
        # ---- 偏差超限: 自适应重划(干净步距), 换新首站带重跑 03 ----
        if not (w2 > 0.05):
            raise ValueError(f"首站实喷带宽异常: {w2:.3f}m —— 请检查 03 结果")
        return _readjust(plan, run_dir, w2, s_min,
                         f"实喷带宽 {w2:.3f}m ≠ 条带宽 {s0:.3f}m"
                         f"(偏差 {abs(w2 - s0) * 100:.1f}cm > {tol * 1000:.0f}mm)")
    # ---- 收敛: 写实喷带并校验中心 ----
    # 中心位置: 期望=首站条带中心, 实际=阶段B 实喷带中心
    stations = plan.get("stations") or []
    if not stations:
        raise ValueError(f"{run_dir}/multi_station_plan.json 缺 stations —— "
                         f"请先跑 14(阶段A)生成条带划分")
    exp_c = float(stations[0].get("center", 0.5 * (stations[0]["strip"][0]
                                                    + stations[0]["strip"][1])))
    act_c = 0.5 * (su_lo + su_hi)
    tol_c = min(0.05 * s0, 0.05)               # 条带宽的 5%, 且不超过 5cm
    if abs(act_c - exp_c) > tol_c:
        raise ValueError(
            f"首站实喷带中心 {act_c:.3f}m 与规划条带中心 {exp_c:.3f}m 偏差 "
            f"{abs(act_c - exp_c) * 100:.1f}cm 超过容差 {tol_c * 100:.1f}cm —— "
            f"阶段B 的 03 必须按首站条带(first_plan_band="
            f"{plan.get('first_plan_band')})重跑, 否则喷到墙上别处/墙外, "
            f"无缝拼接被破坏")
    # ---- 高度覆盖(2026-10-21): 顶/底行被 03 顶保护/踢行静默丢掉时, 条带划分
    # "看着无缝"但墙顶/墙底整条漏喷 —— 实测 2m 墙条带 0.48 时 h=1.45 被踢,
    # 高度只剩 0.35~1.35。行高从 trajectory.npz 读实喷行, 缺行则缩带宽重划
    # (条带更窄 -> 实际窗口更窄 -> 顶行跨得满 -> 回到主带)。----
    _h_top = float(_load_json(os.path.join(run_dir, "cfg.json")).get("h_top", 1.45))
    _FLOOR = 0.35      # 多工位蹲姿地板(10_station_app 固定 G1W_HMIN_FLOOR=0.35)
    _h_max = _h_min = None
    try:
        _hs = np.asarray(np.load(os.path.join(run_dir, "trajectory.npz"),
                                 allow_pickle=True)["row_heights"], dtype=float)
        _h_max, _h_min = float(_hs.max()), float(_hs.min())
    except Exception:
        pass                            # npz 缺/坏: 高度校验降级跳过(不阻断)
    if _h_max is not None and (_h_max < _h_top - 0.051 or _h_min > _FLOOR + 0.051):
        _why = (f"顶行只到 {_h_max:.2f}m(< h_top {_h_top:.2f}m)"
                if _h_max < _h_top - 0.051 else f"底行只到 {_h_min:.2f}m(> 地板 0.35m)")
        return _readjust(plan, run_dir, round(w2 - 0.05, 4), s_min,
                         f"高度覆盖缺口: {_why}, 实喷行被 03 顶保护/踢行移出主带"
                         f" —— 缩带宽重划让顶/底行回到主带")
    plan.update(
        band_width=round(w2, 4),
        first_band_actual=[round(su_lo, 4), round(su_hi, 4)],
        converged=True,
        note=f"最少 {plan['n_stations']} 站无缝覆盖整墙 {plan['wall_width']:.2f}m: "
             f"主步距 {s0:.2f}m(带宽独立贴合, 实喷 {w2:.3f}m, 不重叠; "
             f"末条 {plan['steps'][-1]:.3f}m 贴合墙端; 防缝后续按需引入)")
    plan["exec_hint"]["band"] = plan["first_band_actual"]
    plan["exec_hint"]["walk_list"] = _walks_close_on_wall(
        plan["wall_u"][1], act_c, w2, int(plan["n_stations"]))
    plan["exec_hint"].pop("sim_only", None)     # 旧版产物里的过时标注
    plan["exec_hint"]["used_by"] = "仿真+实机(10_station_app.py 的多工位触发都消费本文件)"
    _save_json(os.path.join(run_dir, "multi_station_plan.json"), plan)
    return plan          # 出图由 main() 统一做, 避免 --update 渲染两遍


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run 目录(含 cfg/trajectory_meta)")
    ap.add_argument("--smin", type=float, default=0.30,
                    help="单站名义喷涂宽度下限(m, 用户规范 >=0.30)")
    ap.add_argument("--fig-only", action="store_true",
                    help="只按已有 plan.json 重画图(调试用)")
    ap.add_argument("--update", action="store_true",
                    help="首站满带重跑 03 后: 用实际带宽重算划分并校验(阶段B)")
    a = ap.parse_args()
    if a.update:
        plan = update_after_strip_run(a.run, a.smin)
    elif a.fig_only:
        plan = _load_json(os.path.join(a.run, "multi_station_plan.json"))
    else:
        plan = make_plan(a.run, a.smin)
    plot_plan(a.run, plan)
    if plan.get("mode") == "multi-station-fullcover-v5":
        print(f"[多工位·V5] {plan['n_stations']} 站逐站贴合恰好覆盖整墙 "
              f"{plan['wall_width']}m, 各站条带宽 "
              f"{min(plan['steps']):.2f}~{max(plan['steps']):.2f}m(逐站各自求解)")
        print(f"[多工位·V5] 站位序列 u_robot="
              f"{[st.get('u_robot') for st in plan['stations']]}; "
              f"逐站步距 walk_list={plan['exec_hint']['walk_list']}")
    else:
        print(f"[多工位] 最少 {plan['n_stations']} 站无缝, 主步距 {plan['steps'][0]:.2f}m"
              f"(末条 {plan['steps'][-1]:.3f}m 贴合墙端), 墙宽 {plan['wall_width']}m")
        print(f"[多工位] 首站规划带(外扩补偿内收) {plan['first_plan_band']}; "
              f"逐站步距 walk_list={plan['exec_hint']['walk_list']}; "
              f"converged={plan.get('converged')}")


if __name__ == "__main__":
    main()
