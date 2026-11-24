#!/usr/bin/env python3
"""Figures for the colleague retime report."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import h5py

OUT = "/home/yang/桌面/scan-plan-spray/g1-wall-spray/colleague_20261124_retime"
H5 = "/home/yang/文档/xwechat_files/wxid_17b0g8k9vrk922_b4da/msg/file/2026-11/trajectory.hdf5"
ROW_Z = np.array([0.60, 0.75, 0.90, 1.05, 1.20, 1.35, 1.50, 1.65])

# font
font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams["font.family"] = "Noto Sans CJK JP"
plt.rcParams["axes.unicode_minus"] = False

with h5py.File(H5, "r") as f:
    t = f["time_s"][:]
    on = f["spray_on"][:].astype(bool)
    imp = f["impact_xyz_m"][:][on]
    i0, i1 = np.where(on)[0][[0, -1]]
with h5py.File(os.path.join(OUT, "trajectory_retimed_kinematics.hdf5"), "r") as f:
    t2 = f["time_s"][:]
    on2 = f["spray_on"][:].astype(bool)
    imp2 = f["impact_xyz_m"][:][on2]

v0 = np.linalg.norm(np.diff(imp[:, 1:], axis=0), axis=1) / 0.001
v2 = np.linalg.norm(np.diff(imp2[:, 1:], axis=0), axis=1) / 0.001
tt0 = t[on][:-1] - 35.0
tt2 = t2[on2][:-1] - 35.0

# ---- fig 1: speed profile ----
fig, ax = plt.subplots(2, 1, figsize=(11, 6.4), sharex=False,
                       gridspec_kw=dict(height_ratios=[1.5, 1]))
for z in ROW_Z:
    ax[0].axhline(z, color="0.85", lw=0.6, zorder=0)
ax[0].plot(tt0, imp[:-1, 2], color="#c44", lw=0.6, label="原始 (同事)")
ax[0].plot(tt2, imp2[:-1, 2], color="#1f77b4", lw=0.7, label="重定时 (本版)")
ax[0].set_ylabel("墙面上落点高度 z (m)")
ax[0].legend(loc="upper right", ncol=2)
ax[0].set_xlabel("喷涂段时间 (s)")
ax[0].set_title("同事轨迹 vs 重定时：走线高度（8 行，行距 0.15 m）")
# speed histogram on straight-row samples (z within 5 mm of a row), smoothed 50 ms
def row_speeds(v, z):
    m = np.abs(z[:, None] - ROW_Z[None, :]).min(1) < 0.005
    k = np.hanning(51); k /= k.sum()
    vs = np.convolve(v, k, mode="same")
    return vs[m]
s0 = row_speeds(v0, imp[:-1, 2]); s2 = row_speeds(v2, imp2[:-1, 2])
bins = np.linspace(0, 0.2, 81)
ax[1].hist(s0, bins=bins, density=True, color="#c44", alpha=0.45, label=f"原始 中位 {np.median(s0):.3f} m/s")
ax[1].hist(s2, bins=bins, density=True, color="#1f77b4", alpha=0.45, label=f"重定时 中位 {np.median(s2):.3f} m/s")
ax[1].axvline(np.median(s0), color="#c44", ls="--", lw=1)
ax[1].axvline(np.median(s2), color="#1f77b4", ls="--", lw=1)
ax[1].set_xlabel("行内墙面速度 (m/s, 50 ms 平滑)")
ax[1].set_ylabel("概率密度")
ax[1].legend()
ax[1].set_title(f"行内速度分布：原始 5–95% 分位 {np.percentile(s0,5):.3f}–{np.percentile(s0,95):.3f}，"
                f"重定时 {np.percentile(s2,5):.3f}–{np.percentile(s2,95):.3f}")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_speed_height.png"), dpi=140)
plt.close(fig)

# ---- fig 2: deposition maps ----
U, V = np.load(os.path.join(OUT, "deposition_grid.npy"))
C0 = np.load(os.path.join(OUT, "deposition_before.npy"))
C1 = np.load(os.path.join(OUT, "deposition_after.npy"))
m = (U >= -0.475) & (U <= 0.27) & (V >= 0.60) & (V <= 1.65)
dev0 = C0 / C0[m].mean() - 1
dev1 = C1 / C1[m].mean() - 1
vmax = 1.5
fig, axs = plt.subplots(1, 2, figsize=(11.5, 5.0), sharey=True)
for ax_, dev, title in [(axs[0], dev0, "原始"), (axs[1], dev1, "重定时")]:
    im = ax_.pcolormesh(U, V, np.clip(dev * 100, -100, vmax * 100), cmap="turbo",
                        vmin=-100, vmax=vmax * 100, shading="auto")
    ax_.plot([-0.475, 0.27, 0.27, -0.475, -0.475], [0.60, 0.60, 1.65, 1.65, 0.60],
             color="k", lw=0.8)
    dv = dev[m]
    ax_.set_title(f"{title}：CV {dv.std():.3f}，范围 {dv.min()*100:+.0f}% ~ {dv.max()*100:+.0f}%")
    ax_.set_xlabel("墙面 y (m)")
    ax_.set_aspect("equal")
axs[0].set_ylabel("墙面 z (m)")
cb = fig.colorbar(im, ax=axs, shrink=0.85, pad=0.02)
cb.set_label("相对平均厚度偏差 (%)")
fig.suptitle("沉积模型复算：行距 0.15 m ≈ 95% 喷幅，条纹是主因（速度只能改沿行/端部）")
fig.savefig(os.path.join(OUT, "fig2_deposition.png"), dpi=145, bbox_inches="tight")
plt.close(fig)

# ---- fig 3: along-row cross-section ----
fig, ax = plt.subplots(figsize=(9, 4.2))
iv = np.argmin(np.abs(V[0, :] - 1.20)); iu = (U[:, 0] >= -0.44) & (U[:, 0] <= 0.24)
for C, name, c in [(C0, "原始", "#c44"), (C1, "重定时", "#1f77b4")]:
    y = C[:, iv]; y = y / y[iu].mean()
    ax.plot(U[:, 0][iu], y[iu], color=c, label=name)
ax.axhline(1.1, color="k", ls="--", lw=0.8); ax.axhline(0.9, color="k", ls="--", lw=0.8)
ax.set_xlabel("沿行方向 y (m)"); ax.set_ylabel("归一化沉积")
ax.set_title("z=1.20 m 行中心线：沿行走线速度均匀化后，条带内起伏明显变小")
ax.set_ylim(0.55, 1.55); ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_alongrow.png"), dpi=140); plt.close(fig)

# ---- fig 4: area comparison ----
labels = ["同事\n(G1+气刷)", "我们 T3\nGM 6行", "我们 T3\nFQ 3行低位"]
w = np.array([0.745, 0.695, 0.450])
h = np.array([1.05, 0.70, 0.28])
d = np.array([0.778, 0.32, 0.32])
fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
for i, (val, lab, ttl) in enumerate([(w, "宽度 (m)", "作业面宽度"), (h, "高度 (m)", "作业面高度"),
                                     (d, "枪口-墙距离 (m)", "喷距")]):
    bars = ax[i].bar(range(3), val, color=["#2a9d8f", "#457b9d", "#9d4e45"])
    ax[i].set_xticks(range(3)); ax[i].set_xticklabels(labels, fontsize=8)
    ax[i].set_title(ttl)
    for b, v_ in zip(bars, val):
        ax[i].text(b.get_x() + b.get_width() / 2, v_ * 1.02, f"{v_:.2f}", ha="center", fontsize=8)
    ax[i].set_ylim(0, max(val) * 1.18)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_area_compare.png"), dpi=140); plt.close(fig)
print("figures written")

# ---- fig 5: per-line deposition profiles before/after ----
fig, axs = plt.subplots(4, 2, figsize=(10.5, 9.0), sharex=True)
axs = axs.ravel()
for i, z in enumerate(ROW_Z[::-1]):
    iv = np.argmin(np.abs(V[0, :] - z))
    m = (U[:, 0] >= -0.475) & (U[:, 0] <= 0.27)
    for C, name, col in [(C0, "原始", "#c44"), (C1, "按线反算", "#1f77b4")]:
        line = C[m, iv]; line = line / line.mean()
        axs[i].plot(U[m, 0], line, color=col, lw=1.0, label=name)
    axs[i].axhline(1.1, color="k", ls="--", lw=0.7)
    axs[i].axhline(0.9, color="k", ls="--", lw=0.7)
    axs[i].set_title(f"z={z:.2f} m", fontsize=9)
    axs[i].set_ylim(0.4, 1.7); axs[i].grid(alpha=0.2)
    if i % 2 == 0: axs[i].set_ylabel("归一化沉积")
    if i >= 6: axs[i].set_xlabel("沿行方向 y (m)")
axs[0].legend(fontsize=8, loc="upper right")
fig.suptitle("8 条行中心线：原始（红）vs 按线反算（蓝），虚线 ±10%")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_line_profiles.png"), dpi=140); plt.close(fig)
print("fig5 written")
