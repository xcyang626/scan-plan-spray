# -*- coding: utf-8 -*-
"""喷嘴多任务控制 —— 传统零空间投影 (nullspace projection) 基线.

24b = 24 的旧枪旁路副本 (2026-11-18, 不覆盖原版; 原版另一会话在用):
  * _task_step / refine_nullspace 入口对 q 做 np.clip(q, lo, hi):
    修"种子带越限腰 rp 时, 首轮收敛检查通过直接返回原种子"的越限泄漏
    (源计划 roll ±25° 的种子曾原样出现在输出里).
  * 滚转软任务参数化: roll_ax/roll_tgt 给定时对齐 R_w @ roll_ax -> roll_tgt
    (57f 用它把旧枪枪身锁在臂外侧 + 上/下半行象限); 缺省行为与 24 完全一致.

任务定义 (用户 2026-10-29 定稿):
  - 右手摆设手已删, 在 wrist_roll_r_link 上刚性固定 10cm 喷嘴;
  - 喷嘴点 = 腕心 + R_w @ (0, 0.10, 0)  (腕系 +y, 默认站姿即世界正下方 10cm);
  - 喷雾轴 = 腕部工具轴 (腕系 -z);
  - 目标不是手, 而是喷嘴点: 喷嘴点跟踪墙面轨迹, 喷雾轴保持墙面法向.

方法: 分层多任务
  主任务 (硬): 喷嘴位置 3 + 喷雾轴 3 = 6 维, 阻尼最小二乘;
  零空间软任务: 手滚(喷嘴挂载方向尽量朝下) + 姿态回拉(源计划 q) + 平滑(q_prev),
               全部经 N = I - J^+ J 投影, 不改变主任务一阶量.
  这是传统基线; 学习版后续用残差零空间策略/可微 QP.

输入: 03 生成的稳定腕心计划 (默认 plan_20261028_w5_opt), 全部 90°.
输出: <out>/trajectory.npz + wall_path.csv + robot_path.csv + meta + 图;
      q 可交给 05 导出 qpos, 22 在 MuJoCo 里看喷嘴实际落点.

用法:
  python 24_nozzle_nullspace.py --src station/t3_plans/plan_20261028_w5_opt \
      --out station/t3_plans/plan_20261029_nozzle_ns
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiangong3_kinematics as T3


# ---------------- 旋转/链 ----------------
def _rotx(a):
    a = np.asarray(a, float)
    c, s = np.cos(a), np.sin(a)
    R = np.zeros(a.shape + (3, 3))
    R[..., 0, 0] = 1.0
    R[..., 1, 1] = c; R[..., 1, 2] = -s
    R[..., 2, 1] = s; R[..., 2, 2] = c
    return R


def _roty(a):
    a = np.asarray(a, float)
    c, s = np.cos(a), np.sin(a)
    R = np.zeros(a.shape + (3, 3))
    R[..., 0, 0] = c; R[..., 0, 2] = s
    R[..., 1, 1] = 1.0
    R[..., 2, 0] = -s; R[..., 2, 2] = c
    return R


def _rotz(a):
    a = np.asarray(a, float)
    c, s = np.cos(a), np.sin(a)
    R = np.zeros(a.shape + (3, 3))
    R[..., 0, 0] = c; R[..., 0, 1] = -s
    R[..., 1, 0] = s; R[..., 1, 1] = c
    R[..., 2, 2] = 1.0
    return R


def _rpy_R(rpy):
    return _rotx(rpy[0]) @ _roty(rpy[1]) @ _rotz(rpy[2])


CHAIN = T3.WAIST + T3.ARM_R
_CHAIN_PRE = [(np.asarray(xyz, float), _rpy_R(rpy), ax)
              for xyz, rpy, ax, lo, hi in CHAIN]
_RAW_LO = np.array([j[3] for j in CHAIN], float)
_RAW_HI = np.array([j[4] for j in CHAIN], float)

# 与 03 同口径: 腰 roll/pitch 收紧到 ±5°; 其余关节留 0.10rad 安全余量
_WRP = np.deg2rad(5.0)
JLO = _RAW_LO.copy()
JHI = _RAW_HI.copy()
JLO[1] = max(JLO[1], -_WRP); JHI[1] = min(JHI[1], _WRP)
JLO[2] = max(JLO[2], -_WRP); JHI[2] = min(JHI[2], _WRP)
_SAFE = np.minimum(0.10, 0.35 * (JHI - JLO))
_SAFE[1] = 0.0
_SAFE[2] = 0.0
JLO_S = JLO + _SAFE
JHI_S = JHI - _SAFE

O_N = np.asarray(T3.NOZZLE_OFFSET, float)        # 腕系喷嘴偏移 (0, 0.10, 0)
O_USE = O_N.copy()                               # 实际跟踪点偏移; --hand 时置 0
N_AX = np.asarray(T3.NOZZLE_AXIS, float)         # 腕系喷雾轴 (0, 0, -1)
E_Y = np.array([0.0, 1.0, 0.0])
_E_AX = {'x': np.array([1., 0., 0.]), 'y': np.array([0., 1., 0.]),
         'z': np.array([0., 0., 1.])}


def chain_points(q, pz):
    """10 关节链的世界关节原点和转轴 (用于躯干排斥/自碰撞)."""
    R = np.eye(3)
    p = np.array([0.0, 0.0, float(pz)])
    orgs = np.empty((10, 3))
    axv = np.empty((10, 3))
    for i, (xyz, R0, ax) in enumerate(_CHAIN_PRE):
        p = p + R @ xyz
        Rr = R @ R0
        axv[i] = Rr @ _E_AX[ax]
        orgs[i] = p
        R = Rr @ {'x': _rotx, 'y': _roty, 'z': _rotz}[ax](q[i])
    return orgs, axv
# 带喷枪 URDF(2026-11-04, tiangong3_airbrush_urdf): airbrush_link 的三个喷嘴中心
# 在 link 系 = (-0.075, 0, 0.0692), 关节原点 (0,0,-0.044) -> 腕系 (-0.075, 0, 0.0252);
# 喷雾轴 = 腕系 +z (mesh 三个收敛喷嘴的开口在 +z 端). 用 --tool airbrush 启用.
# gun90 V2(2026-11-13): 喷枪轴线绕手心z轴公转90°, 位置从手下方移到右臂外侧(-y),
# 喷雾方向不变. 腕系偏移 (-0.075,0,-0.1162) -> (0,-0.075,-0.1162). 旧值见下行注释.
AIRBRUSH_OFFSET = np.array([0.0, -0.0750, -0.0722 - 0.044])
# AIRBRUSH_OFFSET_OLD = np.array([-0.0750, 0.0, -0.0722 - 0.044])  # 手下方原版
AIRBRUSH_AXIS = np.array([0.0, 0.0, -1.0])
# 用户 2026-10-29: 可直接忽略最后一个旋转关节, 固定为常数 (q9=wrist_roll_r).
_FIX_IDX = 9
_FIX_VAL = None
_BRANCH_MODE = "src"                             # 多解分支: src=锚定源计划 / jump=优先连续
H_DOWN = np.array([0.0, 0.0, -1.0])              # 喷嘴"挂在下面"的目标方向


def hand_down_R():
    """工具轴朝 +x(墙面法向)、腕 +y 朝下时的腕姿态.

    默认喷嘴 N_AX=(0,0,-1) 与带喷枪 N_AX=(0,0,+1) 都适用:
    R@N_AX = +x, R@(0,1,0) = (0,0,-1).
    """
    s = 1.0 if float(N_AX[2]) >= 0.0 else -1.0
    zc = np.array([s, 0.0, 0.0])
    yc = np.array([0.0, 0.0, -1.0])
    return np.column_stack([np.cross(yc, zc), yc, zc])


# 手滚朝下的完整腕姿态: 工具轴 +x (默认腕 -z), 腕 +y = 世界 -z
R_HAND_DOWN = hand_down_R()


def _logR(R):
    """旋转矩阵 -> 旋转向量 (轴角), 对 pi 附近也稳定."""
    tr = np.trace(R)
    c = np.clip((tr - 1.0) / 2.0, -1.0, 1.0)
    th = float(np.arccos(c))
    if th < 1e-9:
        return np.zeros(3)
    if abs(np.pi - th) < 1e-6:
        w, v = np.linalg.eig(R)
        idx = int(np.argmin(np.abs(w - 1.0)))
        ax = np.real(v[:, idx])
        return ax / np.linalg.norm(ax) * th
    return th / (2.0 * np.sin(th)) * np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def full_pose_seed(q0, pz, p_n_target, lo, hi, iters=300, R_ref=None):
    """生成"手滚朝下"分支的种子: 6D 腕位姿 IK.

    腕位置 = 喷嘴目标 - R_HAND_DOWN @ O_N (默认喷嘴即 +0.10m);
    腕姿态 = R_HAND_DOWN. 这个 6D 任务在部分点不可行(实测 120/329),
    所以只把它当 5D 喷嘴 IK 的多分支种子, 不直接当最终解.
    24b: R_ref 给定时解到指定腕姿态(57f 用象限姿态做种子, 直接落在
    正确的枪身支上, 避免软任务翻不动 160° 反向支).
    """
    q = np.clip(np.asarray(q0, float).copy(), lo, hi)
    R_t = R_HAND_DOWN if R_ref is None else R_ref
    pw_t = p_n_target - R_t @ O_N
    pe = ae = 9.9
    for _ in range(iters):
        p_n, a_n, p_w, R_w, axv, Jnp, Jna = fk_nozzle_jac(q[None], np.array([pz]))
        p_w, R_w, axv = p_w[0], R_w[0], axv[0]
        r = R_w @ O_N
        Jp = Jnp[0] - np.cross(axv, r[None, :]).T
        ep = pw_t - p_w
        eR = _logR(R_t @ R_w.T)
        pe = float(np.linalg.norm(ep)); ae = float(np.linalg.norm(eR))
        if pe < 1e-3 and ae < 2e-3:
            break
        J = np.vstack([Jp, axv.T])
        if _FIX_VAL is not None:
            J[:, _FIX_IDX] = 0.0
        e = np.concatenate([ep, eR])
        JJt = J @ J.T + (0.02 ** 2) * np.eye(6)
        dq = J.T @ np.linalg.solve(JJt, e)
        nd = float(np.linalg.norm(dq))
        if nd > 0.10:
            dq *= 0.10 / nd
        q = np.clip(q + dq, lo, hi)
        if _FIX_VAL is not None:
            q[_FIX_IDX] = _FIX_VAL
    return q, pe, ae


def fk_nozzle_jac(q, pz):
    """q:(N,10), pz:(N,) -> 喷嘴点/喷雾轴/腕心/腕旋转/雅可比.

    喷嘴点 p_n = p_w + R_w o_n;
    J_np_i = a_i x (p_n - o_i) = Jp_i + a_i x (R_w o_n);
    喷雾轴 a_n = R_w n_ax = -R_w[:,2], J_na 与腕部工具轴相同.
    """
    q = np.atleast_2d(np.asarray(q, float))
    pz = np.atleast_1d(np.asarray(pz, float))
    N = len(q)
    R = np.broadcast_to(np.eye(3), (N, 3, 3)).copy()
    p = np.zeros((N, 3))
    p[:, 2] = pz
    e_ax = {'x': np.array([1., 0., 0.]), 'y': np.array([0., 1., 0.]),
            'z': np.array([0., 0., 1.])}
    orgs = np.empty((N, 10, 3))
    axv = np.empty((N, 10, 3))
    for i, (xyz, R0, ax) in enumerate(_CHAIN_PRE):
        p = p + R @ xyz
        Rr = R @ R0
        axv[:, i] = Rr @ e_ax[ax]
        orgs[:, i] = p
        R = Rr @ {'x': _rotx, 'y': _roty, 'z': _rotz}[ax](q[:, i])
    axis = R @ N_AX
    r = R @ O_USE
    p_n = p + r
    rel = p_n[:, None, :] - orgs
    Jnp = np.cross(axv, rel).transpose(0, 2, 1)       # (N,3,10)
    Jna = np.cross(axv, axis[:, None, :]).transpose(0, 2, 1)
    return p_n, axis, p, R, axv, Jnp, Jna


def elbow_state(q, pz, ref_raw):
    """机器人肩-肘-腕的肘偏移方向、幅值和雅可比.

    与 Tan 2026 的 AEAC 同口径:
      d = (p_w - p_s)/L
      v = p_e - (p_s + d d^T (p_e - p_s))
      h = ||v||, n = v/h
    参考方向 ref_raw 先投影到垂直于 d 的平面再归一化; 返回
    n(3), h, n_ref(3), J_n(3,10), e=n_ref-n.
    """
    q = np.asarray(q, float).reshape(10)
    R = np.eye(3)
    p = np.array([0.0, 0.0, float(pz)])
    orgs = np.empty((10, 3)); axv = np.empty((10, 3))
    e_ax = {'x': np.array([1., 0., 0.]), 'y': np.array([0., 1., 0.]),
            'z': np.array([0., 0., 1.])}
    for i, (xyz, R0, ax) in enumerate(_CHAIN_PRE):
        p = p + R @ xyz
        Rr = R @ R0
        axv[i] = Rr @ e_ax[ax]
        orgs[i] = p
        R = Rr @ {'x': _rotx, 'y': _roty, 'z': _rotz}[ax](q[i])
    p_s, p_e, p_w = orgs[3], orgs[6], p
    J_ps = np.zeros((3, 10)); J_pe = np.zeros((3, 10)); J_pw = np.zeros((3, 10))
    for i in range(3):
        J_ps[:, i] = np.cross(axv[i], p_s - orgs[i])
    for i in range(6):
        J_pe[:, i] = np.cross(axv[i], p_e - orgs[i])
    for i in range(10):
        J_pw[:, i] = np.cross(axv[i], p_w - orgs[i])
    vec = p_w - p_s
    L = float(np.linalg.norm(vec))
    if L < 1e-9:
        return np.zeros(3), 0.0, np.zeros(3), np.zeros((3, 10)), np.zeros(3)
    d = vec / L
    I3 = np.eye(3)
    J_d = (I3 - np.outer(d, d)) @ (J_pw - J_ps) / L
    w = p_e - p_s
    s = float(d @ w)
    p_proj = p_s + d * s
    J_s = J_d.T @ w + d @ (J_pe - J_ps)
    J_proj = J_ps + np.outer(d, J_s) + s * J_d
    v = p_e - p_proj
    h = float(np.linalg.norm(v))
    n = v / max(h, 1e-9)
    J_v = J_pe - J_proj
    J_n = (I3 - np.outer(n, n)) @ J_v / max(h, 1e-9)
    ref = np.asarray(ref_raw, float)
    ref = ref / max(np.linalg.norm(ref), 1e-9)
    r = ref - d * float(d @ ref)
    n_ref = r / np.linalg.norm(r) if np.linalg.norm(r) > 1e-6 else n.copy()
    return n, h, n_ref, J_n, n_ref - n


def _dls(J, e, lam):
    """J:(6,10), e:(6,) -> dq(10), N(10,10)."""
    JJt = J @ J.T + (lam ** 2) * np.eye(J.shape[0])
    y = np.linalg.solve(JJt, e)
    dq = J.T @ y
    Jpinv = J.T @ np.linalg.inv(JJt)
    N = np.eye(J.shape[1]) - Jpinv @ J
    return dq, N


def _axis_eff(a_n, a_target, cone_cos):
    """锥约束后的有效轴向目标.

    cone_cos=None: 硬姿态, 原样返回 a_target(旧行为, 完全不变).
    给定: 若当前轴 a_n 与 a_target 夹角 <= 锥角, 返回 a_n 本身 ->
          轴向误差=0, 轴向任务自动关闭(锥内自由);
          锥外则返回锥面上离 a_n 最近的方向 -> 只把轴推回锥边界.
    这样"喷枪-墙面角>=angle_min"作为约束而不是固定目标, 解不会为了
    满足 90° 而硬扭腕, 连续性由种子/上一点自然保持.
    """
    if cone_cos is None:
        return a_target
    c = float(a_n @ a_target)
    if c >= cone_cos:
        return a_n
    perp = a_n - c * a_target
    n = float(np.linalg.norm(perp))
    if n < 1e-9:
        # 与目标反向的退化情况: 任取一个垂直方向
        aux = np.array([0.0, 0.0, 1.0])
        if abs(float(aux @ a_target)) > 0.9:
            aux = np.array([0.0, 1.0, 0.0])
        perp = aux - float(aux @ a_target) * a_target
        n = max(float(np.linalg.norm(perp)), 1e-9)
    perp = perp / n
    return cone_cos * a_target + np.sqrt(max(0.0, 1.0 - cone_cos ** 2)) * perp


def _task_step_cone(q, pz, p_target, a_target, q_src, q_prev, lo, hi,
                    w_roll=0.25, w_post=0.10, w_smooth=0.30,
                    lam=0.02, max_step=0.12, iters=350,
                    pos_tol=1.0e-3, ax_tol=2.0e-3,
                    roll_ax=None, roll_tgt=None, ax_cone_deg=30.0,
                    w_axis=0.6, roll_deadband_deg=0.0,
                    w_elbow=0.0, elbow_ref=None, elbow_tol=np.deg2rad(20.0),
                    elbow_delta=0.03, elbow_lref=0.40, elbow_wmax=1.0):
    """锥约束版单点 IK: 位置硬任务(3DOF) + 轴向零空间软任务.

    与 _task_step 的区别: 轴向不是硬 6D 目标, 而是锥内的软目标 ——
      * 位置永远优先(硬 3D), 不会为了满足 90° 牺牲落点;
      * 轴向在零空间里被拉向名义(垂直); 只有超出锥角才被推回边界;
      * 因此"枪轴-墙面>=angle_min"是约束而不是固定姿态, 落点精度不受
        角度放宽影响(朴素做法"锥内轴向误差=0"会让姿态漂支, 已实测 70 点
        失败, 不可用).
    连续性和分支由 q_src/q_prev 软任务保持.
    """
    q = np.clip(np.asarray(q, float).copy(), lo, hi)
    if _FIX_VAL is not None:
        q[_FIX_IDX] = _FIX_VAL
    cone_cos = float(np.cos(np.deg2rad(ax_cone_deg)))
    best = None
    for it in range(iters):
        p_n, a_n, p_w, R_w, axv, Jnp, Jna = fk_nozzle_jac(q[None], np.array([pz]))
        p_n, a_n, R_w, axv = p_n[0], a_n[0], R_w[0], axv[0]
        Jnp, Jna = Jnp[0], Jna[0]
        ep = p_target - p_n
        ea = _axis_eff(a_n, a_target, cone_cos) - a_n
        pos_err = float(np.linalg.norm(ep))
        ax_err = float(np.linalg.norm(ea))
        if best is None or pos_err + 0.2 * ax_err < best[0]:
            best = (pos_err + 0.2 * ax_err, q.copy(), pos_err, ax_err)
        if pos_err < pos_tol and ax_err < ax_tol:
            break
        if _FIX_VAL is not None:
            Jnp, Jna = Jnp.copy(), Jna.copy()
            Jnp[:, _FIX_IDX] = 0.0
            Jna[:, _FIX_IDX] = 0.0
        # 主任务(硬): 位置 3D
        JJt = Jnp @ Jnp.T + (lam ** 2) * np.eye(3)
        dq_p = Jnp.T @ np.linalg.solve(JJt, ep)
        N = np.eye(10) - Jnp.T @ np.linalg.inv(JJt) @ Jnp
        # 轴向软任务(零空间): 锥内 -> 拉向名义; 锥外 -> 推回边界
        JaJ = Jna @ Jna.T + (0.03 ** 2) * np.eye(3)
        dq_a = Jna.T @ np.linalg.solve(JaJ, ea)
        # 滚转软任务
        if roll_ax is None:
            h = R_w @ E_Y
            eh = H_DOWN - h
        else:
            h = R_w @ roll_ax
            eh = roll_tgt - h
        # 死区(2026-11-24): 真实喷枪时枪身朝向由腕 roll(q9) 决定; 强制"朝下"
        # 会把自由度的负担推给腰 roll, 实测高位行腰顶限位而失败. 给一个角度
        # 死区: 偏差小于 deadband 时不施加滚转拉力, 只在大偏差时拉回.
        if roll_deadband_deg > 0.0:
            _ch = float(np.clip(h @ roll_tgt, -1.0, 1.0))
            if np.degrees(np.arccos(_ch)) < roll_deadband_deg:
                eh = np.zeros(3)
        Jh = np.cross(axv, h[None, :])
        JhJ = Jh.T @ Jh + (0.03 ** 2) * np.eye(3)
        dq_h = Jh @ np.linalg.solve(JhJ, eh)
        v = (w_axis * dq_a + w_roll * dq_h
             + w_post * (q_src - q) + w_smooth * (q_prev - q))
        # 肘部朝向软任务(2026-11-24): 只允许肘在 n_ref 的 ±elbow_tol 锥内,
        # 超出才在零空间轻推 —— "低肘" 就把 elbow_ref 指向下方.
        if w_elbow > 0.0 and elbow_ref is not None:
            n_e, h_e, nref_e, Jn_e, e_e = elbow_state(q, pz, elbow_ref)
            theta_e = float(np.arccos(np.clip(float(n_e @ nref_e), -1.0, 1.0)))
            excess = max(0.0, theta_e - elbow_tol)
            if excess > 0.0:
                e_use = e_e * (excess / max(theta_e, 1e-9))
                omega = float(elbow_wmax * np.clip(
                    (h_e - elbow_delta) / max(elbow_lref - elbow_delta, 1e-6),
                    0.0, 1.0))
                JnJ = Jn_e @ Jn_e.T + (0.03 ** 2) * np.eye(3)
                dq_e = Jn_e.T @ np.linalg.solve(JnJ, e_use)
                v = v + w_elbow * omega * dq_e
        dq = dq_p + N @ v
        if _FIX_VAL is not None:
            dq[_FIX_IDX] = 0.0
        nd = float(np.linalg.norm(dq))
        if nd > max_step:
            dq *= max_step / nd
        q_new = np.clip(q + dq, lo, hi)
        if _FIX_VAL is not None:
            q_new[_FIX_IDX] = _FIX_VAL
        # 回溯: 位置+锥违反量不降则减半
        p_n2, a_n2, _, _, _, _, _ = fk_nozzle_jac(q_new[None], np.array([pz]))
        e2 = (np.linalg.norm(p_target - p_n2[0])
              + 0.2 * np.linalg.norm(_axis_eff(a_n2[0], a_target, cone_cos)
                                     - a_n2[0]))
        e1 = pos_err + 0.2 * ax_err
        step = 0.5
        while e2 > e1 and step > 0.05:
            q_try = np.clip(q + step * dq, lo, hi)
            if _FIX_VAL is not None:
                q_try[_FIX_IDX] = _FIX_VAL
            p_n2, a_n2, _, _, _, _, _ = fk_nozzle_jac(q_try[None], np.array([pz]))
            e2 = (np.linalg.norm(p_target - p_n2[0])
                  + 0.2 * np.linalg.norm(_axis_eff(a_n2[0], a_target, cone_cos)
                                         - a_n2[0]))
            step *= 0.5
        q = np.clip(q + step * dq, lo, hi)
    p_n, a_n, p_w, R_w, axv, _, _ = fk_nozzle_jac(q[None], np.array([pz]))
    p_n, a_n, p_w, R_w = p_n[0], a_n[0], p_w[0], R_w[0]
    pos_err = float(np.linalg.norm(p_target - p_n))
    ax_err = float(np.linalg.norm(_axis_eff(a_n, a_target, cone_cos) - a_n))
    h = R_w @ (E_Y if roll_ax is None else roll_ax)
    _rtgt = H_DOWN if roll_ax is None else roll_tgt
    roll_err = float(np.linalg.norm(_rtgt - h))
    return q, pos_err, ax_err, roll_err, dict(p_n=p_n, a_n=a_n, p_w=p_w, h=h)


def _task_step(q, pz, p_target, a_target, q_src, q_prev, lo, hi,
               w_roll=0.25, w_post=0.10, w_smooth=0.30,
               lam=0.02, max_step=0.12, iters=350,
               pos_tol=1.0e-3, ax_tol=2.0e-3,
               roll_ax=None, roll_tgt=None, ax_cone_deg=None):
    """单点分层 IK: 主任务喷嘴位姿; 软任务零空间投影. 返回 q, 误差, 信息."""
    if ax_cone_deg is not None:
        return _task_step_cone(q, pz, p_target, a_target, q_src, q_prev,
                               lo, hi, w_roll=w_roll, w_post=w_post,
                               w_smooth=w_smooth, lam=lam, max_step=max_step,
                               iters=iters, pos_tol=pos_tol, ax_tol=ax_tol,
                               roll_ax=roll_ax, roll_tgt=roll_tgt,
                               ax_cone_deg=ax_cone_deg)
    # bugfix(2026-11-18): 种子进门先钳到 [lo,hi]. 否则"种子恰好已达标"时
    # 在 it=0 就 break, 未过任何 clip, 箱外的种子(如源计划宽限位解)原样返回,
    # 调用方(57c 等)的腰/腕限位被绕过(实测 roll 限±10°却返回±25°).
    q = np.clip(np.asarray(q, float).copy(), lo, hi)
    if _FIX_VAL is not None:
        q[_FIX_IDX] = _FIX_VAL
    cone_cos = (float(np.cos(np.deg2rad(ax_cone_deg)))
                if ax_cone_deg is not None else None)
    best = None
    for it in range(iters):
        p_n, a_n, p_w, R_w, axv, Jnp, Jna = fk_nozzle_jac(q[None], np.array([pz]))
        p_n, a_n, R_w, axv = p_n[0], a_n[0], R_w[0], axv[0]
        Jnp, Jna = Jnp[0], Jna[0]
        ep = p_target - p_n
        ea = _axis_eff(a_n, a_target, cone_cos) - a_n
        pos_err = float(np.linalg.norm(ep))
        ax_err = float(np.linalg.norm(ea))
        if best is None or pos_err + 0.2 * ax_err < best[0]:
            best = (pos_err + 0.2 * ax_err, q.copy(), pos_err, ax_err)
        if pos_err < pos_tol and ax_err < ax_tol:
            break
        J = np.vstack([Jnp, Jna])
        if _FIX_VAL is not None:
            J[:, _FIX_IDX] = 0.0
        e = np.concatenate([ep, ea])
        dq, N = _dls(J, e, lam)
        if _FIX_VAL is not None:
            dq[_FIX_IDX] = 0.0
        # 次级任务 1: 挂载方向对齐. 缺省=腕系 +y 朝世界 -z(手滚朝下);
        # roll_ax/roll_tgt 给定时(24b)对齐 R_w@roll_ax -> roll_tgt,
        # 57f 用它把旧枪枪身锁在臂外侧+上/下半行象限(防压管).
        if roll_ax is None:
            h = R_w @ E_Y
            eh = H_DOWN - h
        else:
            h = R_w @ roll_ax
            eh = roll_tgt - h
        Jh = np.cross(axv, h[None, :])            # (10,3)
        JhJ = Jh.T @ Jh + (0.03 ** 2) * np.eye(3)
        dq_h = Jh @ np.linalg.solve(JhJ, eh)
        # 次级任务 2/3: 姿态回拉 + 平滑
        v_sec = (w_roll * dq_h
                 + w_post * (q_src - q)
                 + w_smooth * (q_prev - q))
        dq_sec = N @ v_sec
        dq = dq + dq_sec
        if _FIX_VAL is not None:
            dq[_FIX_IDX] = 0.0
        # 步长限幅 + 关节限位
        nd = float(np.linalg.norm(dq))
        if nd > max_step:
            dq *= max_step / nd
        q_new = np.clip(q + dq, lo, hi)
        if _FIX_VAL is not None:
            q_new[_FIX_IDX] = _FIX_VAL
        # 回溯: 误差不降则减半
        p_n2, a_n2, _, _, _, _, _ = fk_nozzle_jac(q_new[None], np.array([pz]))
        e2 = (np.linalg.norm(p_target - p_n2[0])
              + 0.2 * np.linalg.norm(_axis_eff(a_n2[0], a_target, cone_cos)
                                     - a_n2[0]))
        e1 = pos_err + 0.2 * ax_err
        step = 0.5
        while e2 > e1 and step > 0.05:
            q_try = np.clip(q + step * dq, lo, hi)
            if _FIX_VAL is not None:
                q_try[_FIX_IDX] = _FIX_VAL
            p_n2, a_n2, _, _, _, _, _ = fk_nozzle_jac(q_try[None], np.array([pz]))
            e2 = (np.linalg.norm(p_target - p_n2[0])
                  + 0.2 * np.linalg.norm(_axis_eff(a_n2[0], a_target, cone_cos)
                                         - a_n2[0]))
            step *= 0.5
        q = np.clip(q + step * dq, lo, hi)
    p_n, a_n, p_w, R_w, axv, _, _ = fk_nozzle_jac(q[None], np.array([pz]))
    p_n, a_n, p_w, R_w = p_n[0], a_n[0], p_w[0], R_w[0]
    pos_err = float(np.linalg.norm(p_target - p_n))
    ax_err = float(np.linalg.norm(_axis_eff(a_n, a_target, cone_cos) - a_n))
    h = R_w @ (E_Y if roll_ax is None else roll_ax)
    _rtgt = H_DOWN if roll_ax is None else roll_tgt
    roll_err = float(np.linalg.norm(_rtgt - h))
    return q, pos_err, ax_err, roll_err, dict(p_n=p_n, a_n=a_n, p_w=p_w, h=h)


def refine_nullspace(q, pz, p_target, a_target, q_src, q_prev, lo, hi,
                     w_roll=0.05, w_post=0.20, w_smooth=0.20,
                     w_elbow=0.0, elbow_ref=None, elbow_delta=0.03,
                     elbow_lref=0.40, elbow_wmax=1.0, elbow_tol=np.deg2rad(20.0),
                     pos_guard=1.5e-3, ax_guard=3.0e-3,
                     max_step=0.03, iters=40, w_yaw=0.0, yaw_ref=None,
                     w_body=0.0, body_r=0.24, body_margin=0.03,
                     w_wrist=0.0, wrist_ref=(0.0, 0.0), wrist_dead=0.5,
                     roll_ax=None, roll_tgt=None, ax_cone_deg=None):
    """主任务收敛后, 在零空间里做手滚/姿态/平滑 refinement.

    关键: 主任务误差有一道硬门 (pos_guard/ax_guard), 次级步只要让喷嘴
    误差变差超过 10% 或越过门限就回溯. 这样手滚/姿态是真正的次级任务,
    不会像"边解主任务边投影"把主任务拖崩. ax_cone_deg 给定时轴向误差
    按锥外违反量算(锥内=0, 见 _axis_eff).
    """
    # 24b: 入口钳位, 同 _task_step 的 bugfix — 首轮 guard break 时别把
    # 箱外种子原样返回.
    q = np.clip(np.asarray(q, float).copy(), lo, hi)
    cone_cos = (float(np.cos(np.deg2rad(ax_cone_deg)))
                if ax_cone_deg is not None else None)
    for _ in range(iters):
        p_n, a_n, p_w, R_w, axv, Jnp, Jna = fk_nozzle_jac(q[None], np.array([pz]))
        p_n, a_n, R_w, axv = p_n[0], a_n[0], R_w[0], axv[0]
        Jnp, Jna = Jnp[0], Jna[0]
        ep = p_target - p_n
        ea = _axis_eff(a_n, a_target, cone_cos) - a_n
        pe0 = float(np.linalg.norm(ep))
        ae0 = float(np.linalg.norm(ea))
        if pe0 > pos_guard or ae0 > ax_guard:
            break
        J = np.vstack([Jnp, Jna])
        if _FIX_VAL is not None:
            J[:, _FIX_IDX] = 0.0
        JJt = J @ J.T + (0.01 ** 2) * np.eye(6)
        N = np.eye(10) - J.T @ np.linalg.inv(JJt) @ J
        # 24b: 滚转软任务同 _task_step 的参数化开关
        if roll_ax is None:
            h = R_w @ E_Y
            eh = H_DOWN - h
        else:
            h = R_w @ roll_ax
            eh = roll_tgt - h
        Jh = np.cross(axv, h[None, :])
        JhJ = Jh.T @ Jh + (0.03 ** 2) * np.eye(3)
        dq_h = Jh @ np.linalg.solve(JhJ, eh)
        v = (w_roll * dq_h + w_post * (q_src - q) + w_smooth * (q_prev - q))
        if w_yaw > 0.0 and yaw_ref is not None:
            # 躯干随行程转动(像人用腰带着手臂扫), 零空间软任务
            _e0 = np.zeros(10); _e0[0] = 1.0
            v = v + w_yaw * (float(yaw_ref) - q[0]) * _e0
        if w_elbow > 0.0 and elbow_ref is not None:
            n_e, h_e, nref_e, Jn_e, e_e = elbow_state(q, pz, elbow_ref)
            # 不是固定方向: 只允许在 n_ref 的 ±elbow_tol 锥内自由变化;
            # 超出锥才在零空间里轻推, 锥内完全不动.
            theta_e = float(np.arccos(np.clip(float(n_e @ nref_e), -1.0, 1.0)))
            excess = max(0.0, theta_e - elbow_tol)
            if excess > 0.0:
                e_use = e_e * (excess / max(theta_e, 1e-9))
                omega = float(elbow_wmax * np.clip(
                    (h_e - elbow_delta) / max(elbow_lref - elbow_delta, 1e-6), 0.0, 1.0))
                JnJ = Jn_e @ Jn_e.T + (0.03 ** 2) * np.eye(3)
                dq_e = Jn_e.T @ np.linalg.solve(JnJ, e_use)
                v = v + w_elbow * omega * dq_e
        if w_wrist > 0.0:
            # 腕部舒适: 腕俯仰/腕滚转只在偏离参考超过 deadband 时轻推回
            for _j, _ref in ((8, wrist_ref[0]), (9, wrist_ref[1])):
                _e = float(q[_j] - _ref)
                if abs(_e) > wrist_dead:
                    _v = np.zeros(10); _v[_j] = (_ref - q[_j])
                    v = v + w_wrist * _v
        if w_body > 0.0:
            # 躯干排斥: 肘/腕关节原点离躯干竖轴 < body_r+margin 时,
            # 零空间里往外推(近似把躯干当竖直圆柱; 腰 rp<=25° 时留 margin).
            _orgs, _axv = chain_points(q, pz)
            for _ji in (6, 8):
                _pj = _orgs[_ji]
                _r = float(np.hypot(_pj[0], _pj[1]))
                if _r < body_r + body_margin:
                    if _r < 1e-6:
                        _n = np.array([1.0, 0.0, 0.0])
                    else:
                        _n = np.array([_pj[0], _pj[1], 0.0]) / _r
                    _err = min(body_r + body_margin - _r, 0.05)
                    _Jp = np.zeros((3, 10))
                    for _i in range(_ji):
                        _Jp[:, _i] = np.cross(_axv[_i], _pj - _orgs[_i])
                    _JJ = _Jp @ _Jp.T + (0.03 ** 2) * np.eye(3)
                    _dqb = _Jp.T @ np.linalg.solve(_JJ, _n * _err * 8.0)
                    v = v + w_body * _dqb
        if _FIX_VAL is not None:
            v[_FIX_IDX] = 0.0
        dq = N @ v
        if _FIX_VAL is not None:
            dq[_FIX_IDX] = 0.0
        nd = float(np.linalg.norm(dq))
        if nd > max_step:
            dq *= max_step / nd
        step = 1.0
        accepted = False
        for _bt in range(6):
            q_try = np.clip(q + step * dq, lo, hi)
            p2, a2, _, _, _, _, _ = fk_nozzle_jac(q_try[None], np.array([pz]))
            pe1 = float(np.linalg.norm(p_target - p2[0]))
            ae1 = float(np.linalg.norm(_axis_eff(a2[0], a_target, cone_cos)
                                       - a2[0]))
            bad = (pe1 > pos_guard or ae1 > ax_guard
                   or pe1 > pe0 * 1.10 + 1e-5 or ae1 > ae0 * 1.10 + 1e-5)
            if not bad:
                q = q_try
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
    p_n, a_n, p_w, R_w, axv, _, _ = fk_nozzle_jac(q[None], np.array([pz]))
    p_n, a_n, R_w = p_n[0], a_n[0], R_w[0]
    pe = float(np.linalg.norm(p_target - p_n))
    ae = float(np.linalg.norm(_axis_eff(a_n, a_target, cone_cos) - a_n))
    _hax = R_w @ (E_Y if roll_ax is None else roll_ax)
    re = float(np.linalg.norm((H_DOWN if roll_ax is None else roll_tgt) - _hax))
    info = dict(p_n=p_n, a_n=a_n, p_w=p_w, h=R_w @ E_Y)
    if w_elbow > 0.0 and elbow_ref is not None:
        n_e, h_e, nref_e, Jn_e, e_e = elbow_state(q, pz, elbow_ref)
        theta_e = float(np.arccos(np.clip(float(n_e @ nref_e), -1.0, 1.0)))
        excess = max(0.0, theta_e - elbow_tol)
        info.update(elbow_dir=n_e, elbow_h=h_e, elbow_ref=nref_e,
                    elbow_err=float(np.linalg.norm(e_e)),
                    elbow_excess=excess, elbow_active=bool(excess > 0.0))
    return q, pe, ae, re, info


def build_timing(wall, kind, v_h, v_v, tau, t_min):
    """按路径方向生成非均匀时间轴: 横线慢, 竖线快, 过渡快.

    wall: (N,3) 墙面/喷嘴路径 (用 y/z 判方向)
    kind: 源链路 kind (只用于统计)
    返回 t_wp(N), seg_kind(N-1), seg_speed(N-1)

    速度用一阶惯性从当前速度追目标速度, 时间常数 tau; 因此横->竖的加速
    和竖->横的减速都在 ~tau 内完成 (用户: 中间加速减速必须快). 零长度
    角点(connector->stroke 重复点)给 t_min, 保证时间轴严格递增.
    """
    n = len(wall)
    t = np.zeros(n)
    seg_kind = []
    seg_speed = []
    v = float(v_h)
    for i in range(n - 1):
        ds = float(np.linalg.norm(wall[i + 1] - wall[i]))
        du = abs(float(wall[i + 1, 1] - wall[i, 1]))
        dh = abs(float(wall[i + 1, 2] - wall[i, 2]))
        vertical = dh > du
        vt = float(v_v if vertical else v_h)
        if ds < 1e-9:
            dt = float(t_min)
            v = vt
        else:
            dt_est = ds / max(vt, 1e-6)
            if tau > 0:
                v = v + (vt - v) * (1.0 - np.exp(-dt_est / tau))
            else:
                v = vt
            dt = ds / max(v, 1e-6)
        t[i + 1] = t[i] + dt
        seg_kind.append("vertical" if vertical else "horizontal")
        seg_speed.append(float(ds / max(dt, 1e-9)))
    return t, np.array(seg_kind), np.array(seg_speed)


def solve_point(p_target, a_target, q_seeds, pz, q_src, q_prev, lo, hi, first=False,
                branch_jump_w=0.0, **kw):
    """多 seed 试解, 取收敛且**最接近源计划 q** 的解.

    源计划 q 是已连续整流的腕心解; 喷嘴目标只下移 10cm, 源解就在同一
    分支附近. 如果只按"离上一点最近"选, 多解 IK 会沿另一支漂走再跳回
    (实测 195->196 跳 2.28rad). 因此把源解距离作为首选, 上一点距离只作
    同源距离下的次序键.
    """
    cand = []
    for q0 in q_seeds:
        q, pe, ae, re, info = _task_step(q0, pz, p_target, a_target,
                                         q_src, q_prev, lo, hi, **kw)
        # ok 只用于候选排序; 这里必须用求解精度(1mm/2mrad)而不是实机
        # 放宽后的验收值. 否则放宽验收会让"源分支但差 4mm"的候选排到
        # "另一分支但差 1mm"的前面, 反而把墙面落点误差放大.
        ok = (pe < kw.get("pos_tol", 1e-3) + 1e-6
              and ae < kw.get("ax_tol", 2e-3) + 1e-6)
        jump = float(np.linalg.norm(q - q_prev))
        dsrc = float(np.linalg.norm(q - q_src))
        # 分支选择: 默认以源计划 q 为锚 (源解已连续整流, 喷嘴目标只下移 10cm).
        # 换工具(--tool airbrush)时源解在另一分支, 用 --branch-mode jump:
        # 只按相邻点连续选, 否则会锚到旧喷嘴分支上.
        cost = (jump if _BRANCH_MODE == "jump"
                else dsrc + float(branch_jump_w) * jump)
        cand.append((0 if ok else 1, cost, jump, pe + 0.2 * ae,
                     q, pe, ae, re, info, ok))
    cand.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    _, _, _, _, q, pe, ae, re, info, ok = cand[0]
    return q, pe, ae, re, info, ok


def main():
    global _FIX_VAL, O_USE, O_N, N_AX, R_HAND_DOWN, _BRANCH_MODE
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(
        BASE, "station/t3_plans/plan_20261028_w5_opt"))
    ap.add_argument("--out", default=os.path.join(
        BASE, "station/t3_plans/plan_20261029_nozzle_ns"))
    ap.add_argument("--max-points", type=int, default=0)
    ap.add_argument("--hand", action="store_true",
                    help="用手腕/手中心作为跟踪点(不挂喷枪): 偏移置 0, 关手滚任务")
    ap.add_argument("--tool", choices=["nozzle", "airbrush"], default="nozzle",
                    help="工具模型: nozzle=旧10cm喷嘴(腕系 -z); "
                         "airbrush=带喷枪URDF三喷嘴中心(腕系 +z)")
    ap.add_argument("--waist-rp-deg", type=float, default=5.0,
                    help="腰 roll/pitch 限位(deg); 带喷枪需要更大补偿角, 建议 25")
    ap.add_argument("--branch-mode", choices=["src", "jump"], default="src",
                    help="多解分支选择: src=锚定源计划; jump=优先相邻连续(换工具用)")
    ap.add_argument("--d-wrist", type=float, default=0.40)
    ap.add_argument("--dz", type=float, default=None,
                    help="行高下移 m; 默认喷嘴 0.10, --hand 0")
    ap.add_argument("--w-roll", type=float, default=0.0)
    ap.add_argument("--w-post", type=float, default=0.0)
    ap.add_argument("--w-smooth", type=float, default=0.0)
    ap.add_argument("--w-roll-ref", type=float, default=0.05)
    ap.add_argument("--w-post-ref", type=float, default=0.20)
    ap.add_argument("--w-smooth-ref", type=float, default=0.20)
    ap.add_argument("--no-safe-limits", action="store_true")
    ap.add_argument("--no-refine", action="store_true")
    ap.add_argument("--accept-pos-mm", type=float, default=None,
                    help="计划自检接受的位置误差 mm (默认 1.5; --relaxed 5.0)")
    ap.add_argument("--accept-ax-deg", type=float, default=None,
                    help="计划自检接受的轴误差 deg (默认 3.0; --relaxed 5.0)")
    ap.add_argument("--pos-guard-mm", type=float, default=None,
                    help="零空间 refinement 的主任务护栏 mm (默认 1.5)")
    ap.add_argument("--ax-guard-deg", type=float, default=None,
                    help="零空间 refinement 的轴护栏 deg (默认 3.0)")
    ap.add_argument("--relaxed", action="store_true",
                    help="实机放宽档: 验收/护栏 5mm/5deg; 显式数值优先")
    ap.add_argument("--fix-q9-deg", type=float, default=None,
                    help="把 wrist_roll_r (q9) 固定为该角度(deg); 默认不固定")
    ap.add_argument("--v-h", type=float, default=0.035,
                    help="横线速度 m/s (慢, 保证喷涂覆盖)")
    ap.add_argument("--v-v", type=float, default=0.15,
                    help="竖线/换行连接段速度 m/s (快, 防涂料堆积)")
    ap.add_argument("--tau-trans", type=float, default=0.08,
                    help="横竖切换速度时间常数 s (越小加减速越急)")
    ap.add_argument("--t-min", type=float, default=0.02,
                    help="零长度角点的最小时间 s (时间轴严格递增)")
    ap.add_argument("--no-timing", action="store_true",
                    help="不生成非均匀时间轴(回退 0.36s/点)")
    ap.add_argument("--upsample", type=int, default=1,
                    help="路径加密倍数(2=0.02m->0.01m), 用于压角点几何偏差")
    ap.add_argument("--pelvis-z", type=float, default=None,
                    help="固定骨盆高(m), 例如 0.99; 默认沿用源计划 0.96~0.988")
    ap.add_argument("--base-yaw-deg", type=float, default=0.0,
                    help="机器人基座相对墙面的偏航角(deg); 正=逆时针")
    ap.add_argument("--branch-jump-w", type=float, default=0.0,
                    help="分支选择里相邻 q 跳变的权重; 斜站/大偏航建议 0.5~1.0")
    ap.add_argument("--elbow-ref", type=float, nargs=3, default=None,
                    help="自设肘方向(机器人基座系, 3 个数); 默认不启用")
    ap.add_argument("--w-body", type=float, default=0.0,
                    help="躯干排斥零空间权重(防止前臂穿胸, 0=关闭)")
    ap.add_argument("--body-r", type=float, default=0.24,
                    help="躯干排斥圆柱半径 m")
    ap.add_argument("--body-margin", type=float, default=0.03,
                    help="躯干排斥安全余量 m")
    ap.add_argument("--w-yaw", type=float, default=0.0,
                    help="腰 yaw 跟随行程的零空间权重(躯干扫动, 0=关闭)")
    ap.add_argument("--yaw-slope", type=float, default=0.0,
                    help="腰 yaw 参考斜率 rad/m: yaw_ref=slope*(u-center)")
    ap.add_argument("--yaw-center", type=float, default=None,
                    help="yaw 参考中心 u (默认取带中点)")
    ap.add_argument("--w-elbow", type=float, default=0.0,
                    help="零空间肘方向任务权重; 0=关闭")
    ap.add_argument("--elbow-delta", type=float, default=0.03,
                    help="肘偏移死区 m (接近伸直时降权)")
    ap.add_argument("--elbow-lref", type=float, default=0.40,
                    help="肘偏移参考长度 m")
    ap.add_argument("--elbow-tol-deg", type=float, default=20.0,
                    help="肘方向允许范围(相对 n_ref 的锥半角, deg); 锥内不干预")
    ap.add_argument("--elbow-wmax", type=float, default=1.0,
                    help="肘方向自适应权重上限")
    args = ap.parse_args()
    # --relaxed 只补未显式给出的值; 例如 --relaxed --accept-pos-mm 10 保留 10.
    if args.relaxed:
        if args.accept_pos_mm is None: args.accept_pos_mm = 5.0
        if args.accept_ax_deg is None: args.accept_ax_deg = 5.0
        if args.pos_guard_mm is None: args.pos_guard_mm = 5.0
        if args.ax_guard_deg is None: args.ax_guard_deg = 5.0
    if args.accept_pos_mm is None: args.accept_pos_mm = 1.5
    if args.accept_ax_deg is None: args.accept_ax_deg = 3.0
    if args.pos_guard_mm is None: args.pos_guard_mm = 1.5
    if args.ax_guard_deg is None: args.ax_guard_deg = 3.0
    if args.dz is None:
        args.dz = 0.0 if (args.hand or args.tool == "airbrush") else float(O_N[1])
    accept_pos = args.accept_pos_mm * 1e-3
    accept_ax = float(np.deg2rad(args.accept_ax_deg))
    pos_guard = args.pos_guard_mm * 1e-3
    ax_guard = float(np.deg2rad(args.ax_guard_deg))
    # 策略标签只用于记录/打印; 不参与求解.
    _looser = (args.accept_pos_mm > 1.5 or args.accept_ax_deg > 3.0
               or args.pos_guard_mm > 1.5 or args.ax_guard_deg > 3.0)
    _tighter = (args.accept_pos_mm < 1.5 or args.accept_ax_deg < 3.0
                or args.pos_guard_mm < 1.5 or args.ax_guard_deg < 3.0)
    _policy = "relaxed" if _looser else ("tight" if _tighter else "strict")
    if args.tool == "airbrush":
        O_N = AIRBRUSH_OFFSET.copy()
        N_AX = AIRBRUSH_AXIS.copy()
        # 多喷头出料端 -z 朝墙; 法兰/手心侧 +z 在手上
        R_HAND_DOWN = hand_down_R()
    _BRANCH_MODE = args.branch_mode
    if args.hand:
        O_USE = np.zeros(3)
        args.w_roll = 0.0
        args.w_roll_ref = 0.0
    else:
        O_USE = O_N.copy()
    if args.fix_q9_deg is not None:
        _FIX_VAL = float(np.deg2rad(args.fix_q9_deg))

    src = os.path.abspath(args.src)
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    tj = np.load(os.path.join(src, "trajectory.npz"), allow_pickle=True)
    wall_src = tj["wall_xyz"].astype(float)
    q_src = tj["q"].astype(float)
    if _FIX_VAL is not None:
        q_src[:, _FIX_IDX] = _FIX_VAL
    pz_src = tj["pelvis"].astype(float)
    n0 = len(wall_src)
    axis_src0 = (tj["axis"].astype(float) if "axis" in tj
                 else np.tile([1., 0., 0.], (n0, 1)))
    wall_u0 = (tj["wall_u"].astype(float) if "wall_u" in tj
               else np.zeros(n0))
    wall_h0 = (tj["wall_h"].astype(float) if "wall_h" in tj
               else wall_src[:, 2].copy())
    kind_src0 = (tj["kind"][:n0] if "kind" in tj
                 else np.array(["stroke"] * n0))
    cls0 = (tj["cls"][:n0] if "cls" in tj
            else np.array(["red"] * n0))
    zone0 = (tj["zone"][:n0] if "zone" in tj
             else np.array(["stand"] * n0))
    if args.upsample and args.upsample > 1:
        f_up = int(args.upsample)
        uu = np.linspace(0.0, n0 - 1.0, (n0 - 1) * f_up + 1)
        i0 = np.floor(uu).astype(int)
        i1 = np.minimum(i0 + 1, n0 - 1)
        fr = uu - i0

        def _lin(arr):
            arr = np.asarray(arr)
            if arr.ndim == 1:
                return arr[i0] * (1.0 - fr) + arr[i1] * fr
            return arr[i0] * (1.0 - fr)[:, None] + arr[i1] * fr[:, None]

        wall_src = _lin(wall_src)
        q_src = _lin(q_src)
        pz_src = _lin(pz_src)
        axis_src0 = _lin(axis_src0)
        wall_u0 = _lin(wall_u0)
        wall_h0 = _lin(wall_h0)
        kind_src0 = np.asarray(kind_src0)[i0]
        cls0 = np.asarray(cls0)[i0]
        zone0 = np.asarray(zone0)[i0]
        print(f"[ns] 路径加密 x{f_up}: {n0} -> {len(wall_src)} 点")
    n_all = len(wall_src)
    n = n_all if args.max_points <= 0 else min(n_all, args.max_points)
    kind_src = kind_src0[:n]
    if args.pelvis_z is not None:
        pz_use = np.full(n, float(args.pelvis_z))
    else:
        pz_use = pz_src[:n].copy()

    # 目标: 喷嘴点 = 原腕心平面 x - d_wrist, 行高下移 dz; 喷雾轴 = 原计划轴.
    # 注意 03 的 q 是**机器人基座系**, 而 wall_xyz/rob_xyz 是工位系(世界);
    # 两者差 stations.base (本计划 y=0.535). IK 目标必须先换到基座系, 否则
    # 会把 0.535m 的站位偏置当成跟踪误差.
    meta_src = json.load(open(os.path.join(src, "trajectory_meta.json"), encoding="utf8"))
    base = meta_src.get("stations", {}).get("base", {"x": 0.0, "y": 0.0})
    bx, by = float(base.get("x", 0.0)), float(base.get("y", 0.0))
    axis_src = axis_src0
    p_target_w = np.column_stack([
        wall_src[:, 0] - args.d_wrist,
        wall_src[:, 1],
        wall_src[:, 2] - args.dz,
    ])
    # 斜着站: 基座绕 z 转 base_yaw; 世界目标换到机器人基座系.
    # p_base = R_z(-β) (p_world - base_xy); a_base = R_z(-β) a_world.
    _byaw = np.deg2rad(float(args.base_yaw_deg))
    _Rb = _rotz(np.array(_byaw))
    p_target = (p_target_w - np.array([bx, by, 0.0])) @ _Rb
    a_target = _Rb.T @ axis_src[0]
    a_target = np.broadcast_to(a_target, axis_src.shape).copy()
    wall_new = np.column_stack([
        wall_src[:, 0],
        wall_src[:, 1],
        wall_src[:, 2] - args.dz,
    ])
    if args.no_timing:
        t_wp = np.arange(n, dtype=float) * 0.36
        seg_kind = np.array([], dtype=object)
        seg_speed = np.array([], dtype=float)
    else:
        t_wp, seg_kind, seg_speed = build_timing(
            wall_new[:n], kind_src, args.v_h, args.v_v,
            args.tau_trans, args.t_min)
    if len(t_wp) > 1:
        if np.any(np.diff(t_wp) <= 0):
            raise SystemExit("[ns] 时间轴非严格递增, 检查 --t-min / 路径重复点")
        print(f"[ns] 时间轴 {t_wp[-1]:.1f}s (横线 {args.v_h:.3f} m/s / "
              f"竖线 {args.v_v:.3f} m/s / tau {args.tau_trans:.2f}s); "
              f"seg {len(seg_speed)} 段")

    wrp = float(np.deg2rad(args.waist_rp_deg))
    if args.no_safe_limits:
        lo, hi = _RAW_LO.copy(), _RAW_HI.copy()
    else:
        _safe = np.minimum(0.10, 0.35 * (_RAW_HI - _RAW_LO))
        _safe[1] = 0.0
        _safe[2] = 0.0
        lo, hi = _RAW_LO + _safe, _RAW_HI - _safe
    # 腰 roll/pitch 保持 ±waist-rp-deg (默认 5°, 带喷枪建议 25°)
    lo[1] = max(lo[1], -wrp); hi[1] = min(hi[1], wrp)
    lo[2] = max(lo[2], -wrp); hi[2] = min(hi[2], wrp)
    if _FIX_VAL is not None:
        lo[_FIX_IDX] = hi[_FIX_IDX] = _FIX_VAL

    q_out = np.zeros((n, 10))
    pe = np.zeros(n); ae = np.zeros(n); re = np.zeros(n)
    ok = np.zeros(n, bool)
    pn = np.zeros((n, 3)); an = np.zeros((n, 3)); pw = np.zeros((n, 3))
    hvec = np.zeros((n, 3))
    edir = np.zeros((n, 3)); eh = np.zeros(n); eref = np.zeros((n, 3)); eerr = np.zeros(n)
    eexc = np.zeros(n); eact = np.zeros(n, bool)
    q_prev = q_src[0].copy()
    print(f"[ns] 源 {src}")
    if args.pelvis_z is not None:
        print(f"[ns] 骨盆高固定 {args.pelvis_z:.3f} m (脚部固定)")
    if abs(args.base_yaw_deg) > 1e-9:
        print(f"[ns] 基座斜站 yaw {args.base_yaw_deg:+.1f}° (目标已换到基座系)")
    print(f"[ns] 目标喷嘴 x={p_target[0,0]:.3f} z={p_target[:,2].min():.3f}~{p_target[:,2].max():.3f} "
          f"轴=+x; 源行高 {wall_src[:,2].min():.3f}~{wall_src[:,2].max():.3f}")
    _yaw_center = (args.yaw_center if args.yaw_center is not None
                   else 0.5 * (float(wall_u0.min()) + float(wall_u0.max())))
    _yaw_ref = args.yaw_slope * (wall_u0 - _yaw_center)
    for i in range(n):
        # 手滚朝下分支种子 + 上一点解 + 源解; 5D 喷嘴 IK 再从各种子收敛,
        # 按 (手滚误差 + 连续性) 选分支.
        q_full, _, _ = full_pose_seed(q_src[i], pz_use[i], p_target[i], lo, hi)
        seeds = [q_prev, q_full, q_src[i]]
        q, e1, e2, er, info, good = solve_point(
            p_target[i], a_target[i], seeds, pz_use[i], q_src[i], q_prev,
            lo, hi, first=(i == 0), branch_jump_w=args.branch_jump_w,
            w_roll=args.w_roll, w_post=args.w_post,
            w_smooth=args.w_smooth)
        if not args.no_refine:
            q, e1, e2, er, info = refine_nullspace(
                q, pz_use[i], p_target[i], a_target[i],
                q_src[i], q_prev, lo, hi,
                w_roll=args.w_roll_ref, w_post=args.w_post_ref,
                w_smooth=args.w_smooth_ref,
                w_elbow=args.w_elbow, elbow_ref=args.elbow_ref,
                elbow_delta=args.elbow_delta, elbow_lref=args.elbow_lref,
                elbow_wmax=args.elbow_wmax,
                elbow_tol=np.deg2rad(args.elbow_tol_deg),
                pos_guard=pos_guard, ax_guard=ax_guard,
                w_yaw=args.w_yaw, yaw_ref=_yaw_ref[i],
                w_body=args.w_body, body_r=args.body_r,
                body_margin=args.body_margin)
            good = (e1 < accept_pos + 1e-6 and e2 < accept_ax + 1e-6)
        q_out[i] = q; pe[i] = e1; ae[i] = e2; re[i] = er; ok[i] = good
        pn[i] = info["p_n"]; an[i] = info["a_n"]; pw[i] = info["p_w"]; hvec[i] = info["h"]
        if "elbow_dir" in info:
            edir[i] = info["elbow_dir"]; eh[i] = info["elbow_h"]
            eref[i] = info["elbow_ref"]; eerr[i] = info["elbow_err"]
            eexc[i] = info.get("elbow_excess", 0.0)
            eact[i] = bool(info.get("elbow_active", False))
        q_prev = q
        if (i + 1) % 20 == 0 or i == n - 1:
            print(f"[ns] {i+1}/{n}  pos {e1*1000:5.2f}mm  ax {np.degrees(e2):5.2f}deg  "
                  f"roll {er:.3f}  {'OK' if good else 'FAIL'}", flush=True)

    # 连续性
    dq_adj = np.linalg.norm(np.diff(q_out, axis=0), axis=1) if n > 1 else np.zeros(0)
    _policy_cn = {"relaxed": "实机放宽", "tight": "自定义收紧",
                  "strict": "仿真严格"}[_policy]
    print(f"[ns] 验收 {_policy_cn} "
          f"±{args.accept_pos_mm:.1f}mm/±{args.accept_ax_deg:.1f}deg "
          f"(护栏 {args.pos_guard_mm:.1f}mm/{args.ax_guard_deg:.1f}deg)")
    print(f"[ns] 收敛 {int(ok.sum())}/{n}; pos max {pe.max()*1000:.2f}mm "
          f"mean {pe.mean()*1000:.2f}mm; ax max {np.degrees(ae.max()):.2f}deg")
    if len(dq_adj):
        print(f"[ns] 相邻 q 最大 {dq_adj.max():.3f}rad (p95 {np.percentile(dq_adj,95):.3f})")
    if not args.hand:
        print(f"[ns] 手滚误差 max {re.max():.3f} mean {re.mean():.3f} "
              f"(0=喷嘴正下方, 2=正上方)")
        print("[ns] 手滚是次级软任务; 硬锁 roll 朝下在部分行不可行, "
              "残差已写入 meta.hand_down_err")
    if args.w_elbow > 0.0 and args.elbow_ref is not None:
        print(f"[ns] 肘方向范围(±{args.elbow_tol_deg:.0f}°): "
              f"h {eh.min():.3f}~{eh.max():.3f}m, n std {np.round(edir.std(0),3)}, "
              f"active {eact.mean()*100:.1f}%")

    # 输出字段
    wall_u = wall_u0[:n]
    wall_h = wall_h0[:n] - args.dz
    kind = kind_src0[:n]
    cls = cls0[:n]
    zone = zone0[:n]
    row_heights = (tj["row_heights"].astype(float) - args.dz
                   if "row_heights" in tj else np.unique(np.round(wall_h, 4)))
    row_params = []
    if "row_params" in tj:
        _keys = ["h", "z_w", "angle_deg", "dir", "zone", "u_lo", "u_hi"]
        for rp in tj["row_params"]:
            if isinstance(rp, dict):
                d = dict(rp)
            else:
                vals = list(rp)
                d = {k: vals[i] for i, k in enumerate(_keys) if i < len(vals)}
            if "h" in d: d["h"] = float(d["h"]) - args.dz
            if "z_w" in d: d["z_w"] = float(d["z_w"]) - args.dz
            # numpy scalar -> Python (json.dump 不接受 np.int32/np.float32)
            d = {k: (v.item() if isinstance(v, np.generic) else v)
                 for k, v in d.items()}
            row_params.append(d)
    else:
        row_params = [{"h": float(h)} for h in row_heights]
    meta = dict(meta_src)
    if args.pelvis_z is not None:
        meta["stations"] = dict(meta.get("stations", {}))
        meta["stations"]["stand_pelvis"] = [float(args.pelvis_z)] * 2
    meta.update({
        "method": ("hand_nullspace_projection" if args.hand
                   else "nozzle_nullspace_projection"),
        "tool_model": args.tool,
        "waist_rp_limit_deg": float(args.waist_rp_deg),
        "hand_tracked": bool(args.hand),
        "nozzle_tracked": not args.hand,
        "nozzle_offset_wrist_m": [float(v) for v in O_USE],
        "nozzle_axis_wrist": [float(v) for v in N_AX],
        "d_wrist": float(args.d_wrist),
        "gun_len": float(args.dz),
        "row_heights": [round(float(v), 4) for v in row_heights],
        "row_params": row_params,
        "h_min_row": float(np.min(wall_h)),
        "h_top": float(np.max(wall_h)),
        "h_min_sprayed": float(np.min(wall_h)),
        "n_points": int(n),
        "ik_strict": int(ok.sum()),
        "ik_loose": int(n - ok.sum()),
        "ik_fail": int(n - ok.sum()),
        "tracked_point": ("hand" if args.hand else "nozzle"),
        "accuracy_policy": _policy,
        "accept_pos_mm": float(args.accept_pos_mm),
        "accept_ax_deg": float(args.accept_ax_deg),
        "pos_guard_mm": float(args.pos_guard_mm),
        "ax_guard_deg": float(args.ax_guard_deg),
        "nozzle_pos_err_mm": {"max": float(pe.max() * 1000),
                              "mean": float(pe.mean() * 1000)},
        "nozzle_axis_err_deg": {"max": float(np.degrees(ae.max())),
                                "mean": float(np.degrees(ae.mean()))},
        "hand_down_err": (None if args.hand else
                          {"max": float(re.max()), "mean": float(re.mean())}),
        "q_adj_max_rad": float(dq_adj.max()) if len(dq_adj) else 0.0,
        # 以下三项必须按本次解重算: meta_src 里是源(腕心)计划的统计,
        # 换工具后直接继承会虚报连续性和贴限位点数.
        "q_contig_max": float(dq_adj.max()) if len(dq_adj) else 0.0,
        "q_jumps_gt06": int(np.sum(dq_adj > 0.6)),
        "joint_margin_min": float(np.min(np.minimum(q_out - lo, hi - q_out))),
        "joint_limit_points": int(np.sum(
            np.min(np.minimum(q_out - lo, hi - q_out), axis=1) < 0.01)),
        "nullspace_weights": {
            "stage1_primary": "dls_no_secondary",
            "refine_hand_roll": args.w_roll_ref,
            "refine_posture": args.w_post_ref,
            "refine_smooth": args.w_smooth_ref,
            "refine_pos_guard_mm": float(args.pos_guard_mm),
            "refine_axis_guard_deg": float(args.ax_guard_deg),
        },
        "branch_selection": ("nearest_jump" if _BRANCH_MODE == "jump"
                             else "source_anchored"),
        "full_pose_seed": True,
        "fix_q9_deg": (None if args.fix_q9_deg is None else float(args.fix_q9_deg)),
        "upsample": int(args.upsample),
        "nominal_point_spacing_m": (0.02 / max(1, int(args.upsample))),
        "pelvis_z_fixed": (None if args.pelvis_z is None else float(args.pelvis_z)),
        "base_yaw_deg": float(args.base_yaw_deg),
        "base_yaw_rad": float(_byaw),
        "hand_roll_note": ("带喷枪: 三喷嘴中心 + 枪轴为 6 维主任务, 绕枪轴的滚转只做"
                           "带主任务误差门的零空间软任务"
                           if args.tool == "airbrush" else
                           "喷嘴 10cm 横向偏置使 roll 与喷嘴位置强耦合; "
                           "硬锁 roll 朝下的 6D 腕姿态在部分行不可行, "
                           "故 roll 只做带主任务误差门的零空间软任务"),
        "limits": {"safe": not args.no_safe_limits,
                   "waist_rp_deg": float(args.waist_rp_deg)},
        "elbow_nullspace": {
            "enabled": bool(args.w_elbow > 0.0 and args.elbow_ref is not None),
            "ref_base": (list(map(float, args.elbow_ref))
                         if args.elbow_ref is not None else None),
            "w_elbow": float(args.w_elbow),
            "delta_m": float(args.elbow_delta),
            "l_ref_m": float(args.elbow_lref),
            "w_max": float(args.elbow_wmax),
            "tol_deg": float(args.elbow_tol_deg),
            "active_fraction": (float(eact.mean()) if args.w_elbow > 0.0 else None),
            "h_min_max_m": ([float(eh.min()), float(eh.max())]
                            if args.w_elbow > 0.0 else None),
            "dir_std": ([float(v) for v in edir.std(0)]
                        if args.w_elbow > 0.0 else None),
            "err_mean": (float(eerr.mean()) if args.w_elbow > 0.0 else None),
        },
        "timing_law": (None if args.no_timing else {
            "v_horizontal_mps": float(args.v_h),
            "v_vertical_mps": float(args.v_v),
            "tau_transition_s": float(args.tau_trans),
            "t_min_corner_s": float(args.t_min),
            "duration_s": float(t_wp[-1]) if len(t_wp) else 0.0,
            "horizontal_time_s": float(np.sum(np.diff(t_wp)[seg_kind == "horizontal"]))
            if len(seg_kind) else 0.0,
            "vertical_time_s": float(np.sum(np.diff(t_wp)[seg_kind == "vertical"]))
            if len(seg_kind) else 0.0,
            "horizontal_segments": int(np.sum(seg_kind == "horizontal"))
            if len(seg_kind) else 0,
            "vertical_segments": int(np.sum(seg_kind == "vertical"))
            if len(seg_kind) else 0,
            "speed_min_mps": float(seg_speed.min()) if len(seg_speed) else 0.0,
            "speed_max_mps": float(seg_speed.max()) if len(seg_speed) else 0.0,
        }),
    })
    pn_w = pn @ _Rb.T + np.array([bx, by, 0.0])
    pw_w = pw @ _Rb.T + np.array([bx, by, 0.0])
    np.savez(os.path.join(out, "trajectory.npz"),
             wall_u=wall_u, wall_h=wall_h, wall_xyz=wall_new[:n],
             kind=kind, cls=cls, zone=zone,
             rob_xyz=pn_w, nozzle_xyz=pn_w, wrist_xyz=pw_w, nozzle_axis=an,
             hand_down_vec=hvec,
             q=q_out, pelvis=pz_use,
             pos_err=pe, axis_err=ae,
             hand_down_err=(np.zeros(n) if args.hand else re), ik_ok=ok,
             spray_angle=np.full(n, 90.0), pitch_deg=np.zeros(n),
             yaw_deg=np.zeros(n), dir=np.ones(n, int),
             row_heights=row_heights, row_params=np.array(row_params, dtype=object),
             uniform_stroke_u=tj["uniform_stroke_u"] if "uniform_stroke_u" in tj else np.array([]),
             u_robot=(np.full(n, float(tj["u_robot"])) if "u_robot" in tj
                      and np.ndim(tj["u_robot"]) == 0 else
                      (tj["u_robot"][:n] if "u_robot" in tj else np.zeros(n))),
             t_wp=t_wp, seg_kind=seg_kind, seg_speed=seg_speed,
             elbow_dir=edir, elbow_h=eh, elbow_ref=eref, elbow_err=eerr,
             elbow_excess=eexc, elbow_active=eact,
             source_plan=os.path.basename(src))
    json.dump(meta, open(os.path.join(out, "trajectory_meta.json"), "w", encoding="utf8"),
              ensure_ascii=False, indent=1)

    # CSV
    with open(os.path.join(out, "wall_path.csv"), "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["seq", "zone", "kind", "class", "u_m", "h_m",
                    "world_x_m", "world_y_m", "world_z_m"])
        for i in range(n):
            w.writerow([i, zone[i], kind[i], cls[i], f"{wall_u[i]:.4f}",
                        f"{wall_h[i]:.4f}", f"{wall_new[i,0]:.4f}",
                        f"{wall_new[i,1]:.4f}", f"{wall_new[i,2]:.4f}"])
    with open(os.path.join(out, "robot_path.csv"), "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["seq", "zone", "kind", "class", "mode", "perp",
                    "wall_u_m", "wall_h_m", "wrist_x_m", "wrist_y_m", "wrist_z_m",
                    "nozzle_x_m", "nozzle_y_m", "nozzle_z_m",
                    "axis_dx", "axis_dy", "axis_dz", "tilt_deg",
                    "spray_angle_deg", "pitch_deg", "yaw_deg", "dir",
                    "ik_ok", "pelvis_z_m", "pos_err_mm", "axis_err_deg",
                    "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9", "q10"])
        for i in range(n):
            w.writerow([i, zone[i], kind[i], cls[i], "stand", 1,
                        f"{wall_u[i]:.4f}", f"{wall_h[i]:.4f}",
                        f"{pw[i,0]+bx:.4f}", f"{pw[i,1]+by:.4f}", f"{pw[i,2]:.4f}",
                        f"{pn[i,0]+bx:.4f}", f"{pn[i,1]+by:.4f}", f"{pn[i,2]:.4f}",
                        f"{an[i,0]:.4f}", f"{an[i,1]:.4f}", f"{an[i,2]:.4f}",
                        f"{0.0:.2f}", f"{90.0:.2f}", f"{0.0:.2f}", f"{0.0:.2f}", 1,
                        int(ok[i]), f"{pz_src[i]:.4f}",
                        f"{pe[i]*1000:.3f}", f"{np.degrees(ae[i]):.3f}"] +
                       [f"{v:.4f}" for v in q_out[i]])

    # 图: 喷嘴轨迹/误差/手滚/关节
    try:
        from common import setup_cn_font
        setup_cn_font()
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(2, 2, figsize=(13, 8.2))
        ax = axs[0, 0]
        ax.plot(wall_new[:, 1], wall_new[:, 2], "-", color="#8a97a8", lw=1.2, label="墙面目标")
        ax.plot(pn[:, 1] + by, pn[:, 2], "-", color="#1f7ac2", lw=2.0, label="喷嘴实际")
        ax.set_xlabel("y (m)"); ax.set_ylabel("z (m)"); ax.set_title("喷嘴轨迹 vs 墙面轨迹")
        ax.grid(alpha=.25); ax.legend(loc="best")
        ax = axs[0, 1]
        ax.plot(np.arange(n), pe * 1000, "-", color="#d64541", lw=1.2)
        ax.set_xlabel("轨迹点"); ax.set_ylabel("位置误差 (mm)")
        ax.set_title(f"喷嘴位置误差 max {pe.max()*1000:.2f}mm / mean {pe.mean()*1000:.2f}mm")
        ax.grid(alpha=.25)
        ax = axs[1, 0]
        ax.plot(np.arange(n), np.degrees(ae), "-", color="#7b4fa0", lw=1.2)
        ax.set_xlabel("轨迹点"); ax.set_ylabel("轴误差 (deg)")
        ax.set_title(f"喷雾轴误差 max {np.degrees(ae.max()):.2f}deg")
        ax.grid(alpha=.25)
        ax = axs[1, 1]
        ax.plot(np.arange(n), re, "-", color="#1e9e6a", lw=1.2)
        ax.set_xlabel("轨迹点"); ax.set_ylabel("手滚偏差")
        ax.set_title("手滚次级任务误差 (0=喷嘴正下方)")
        ax.grid(alpha=.25)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_nozzle_tracking.png"), dpi=160)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(10, 5))
        for j, nm in enumerate(["腰yaw", "腰roll", "腰pitch", "肩p", "肩r", "肩y",
                                 "肘p", "肘y", "腕p", "腕r"]):
            ax.plot(np.degrees(q_out[:, j]), label=nm, lw=1.0)
        ax.set_xlabel("轨迹点"); ax.set_ylabel("deg"); ax.set_title("关节角 (零空间投影解)")
        ax.grid(alpha=.25); ax.legend(ncol=2, fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(out, "fig_joints.png"), dpi=160)
        plt.close(fig)
    except Exception as e:
        print("[ns] 画图跳过:", e)

    print(f"[ns] 输出 {out}/trajectory.npz")
    print(f"[ns] 下一步: G1W_OUT={out} MOTION_VER=view python scripts/05_export_tiangong.py")
    print(f"[ns] 然后:   python scripts/22_view_tiangong_spray.py --plan {out}")


if __name__ == "__main__":
    main()
