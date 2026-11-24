# 重定时工作脚本（原样拷贝）

这些是 2026-11-24 生成 `colleague_20261124_retime/` 的工作脚本，按原工作目录的相对关系拷贝：

- `retime.py`：读同事 HDF5，建 0.1 s bin 的沉积矩阵 A（高斯模型）。
- `feasible.py`：在 A 上找“近恒速 + 关节限值”的 bin 时间权重 `profile.npz`（本目录已带）。
- `timedomain.py`：把 bin 权重转成时间缩放 `k=dt_new/dt_old` 并施加关节限值。
- `smooth_k.py`：早期的“行段恒速 + 0.8 s 平滑”版本（阶段 1，行内仍有 20.8%）。
- `line_opt.py`：按 8 条行中心线的沉积反算 0.1 s 权重（阶段 2，最终版）。
- `sweep_line_smooth.py` / `check_profile.py`：扫平滑宽度、复核线内偏差和关节速度/加速度。
- `validate.py`：1 kHz 重映射 + 关节/腿/骨盆限值 + 沉积图。
- `build_final.py`：导出 100 Hz CSV / 1 kHz 运动学 HDF5 / 报告（`KP` 已改为本目录的 `k_sig0.8.npz`）。
- `make_figs.py`：画 fig1–fig4。

注意：脚本里的输入 HDF5 仍是同事文件的绝对路径（`/home/yang/文档/xwechat_files/...`），换机器/换目录要改 `H5`。`smooth_k.py` 里的中间输出仍写 `/tmp/coll_work_20261124/`，只影响中间文件，不影响交付物。

最终版对应 `k_line_sig0.15.npz`（`line_opt.py` 的 w 再做 0.15 s 平滑），不是
`k_sig0.8.npz`（那是阶段 1 的恒速版）。`build_final.py` 重跑会覆盖
`../retime_report.json`，并丢掉交付版里手工补充的 `line_uniformity` / `validation` /
`conclusion` 三段（重跑后按 `check_profile.py` 的输出重新填）。
