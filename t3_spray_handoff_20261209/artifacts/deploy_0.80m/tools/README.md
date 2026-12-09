# 斜喷广域重建工具（旧枪 + 线性倾斜场，2026-12-02）

```bash
export T3_URDF=$PWD/tools/tiangong3.urdf
export PYTHONPATH=$PWD/tools

# 1) 可达域扫描（α=60°，站位 1.0 m / 喷距 0.43 m，旧枪）
python3 tools/50_scan_wall.py --step 0.10

# 2) 生成 0.90x0.80 m / 9 行 / 线性倾斜场（行边 18°、角 24°）
python3 tools/52_generate_wide.py --out-dir out/wide --theta-deg 18

# 3) 行内等剂量重定时（每行关节速度 <0.78 rad/s）
python3 tools/66_optimize_wide_times2.py --npz out/wide/wide_plan.npz --out-dir out/wide_opt

# 4) 起步/结束段（2 s 站姿静止 / 末行停 1 s / 收臂后 8 s）
python3 tools/71_add_holds.py --csv out/wide_opt/tiangong3_joint_trajectory_10.csv \
  --timing out/wide_opt/timing.json --out-dir out/wide_hold

# 5) 轻量零相位平滑 + 路径复核（窗口 7；行误差 <0.5 mm，轴 <0.05°）
python3 tools/72_smooth_apply.py --csv out/wide_hold/tiangong3_joint_trajectory_10.csv \
  --npz out/wide/wide_plan.npz --timing out/wide_hold/timing.json \
  --out out/wide_final/tiangong3_joint_trajectory_10.csv --window 7

# 6) 斜喷沉积热图 / MuJoCo 查看
python3 tools/53_wide_deposition.py --csv out/wide_final/tiangong3_joint_trajectory_10.csv \
  --out-dir out/dep --heatmap --on 9.7 --off 128.48
python3 tools/53_wide_deposition.py --csv out/wide_final/tiangong3_joint_trajectory_10.csv \
  --out-dir out/dep --view --start 0 --end 144.78 --on 9.7 --off 128.48
```

- **喷枪模型**：旧枪，腕系喷嘴点 (−0.075, 0, −0.14)（手下方 14 cm = 杯中面 11.62 cm + 枪管 2.4 cm，
  即**枪轴中心/枪口**；向后 7.5 cm），喷雾轴 −z。
- **线性倾斜场**：a = normalize(1, K(y−yc), K(z−zc))。不要改回径向 `(y−yc,z−zc)/r`：
  径向在面板中心方向翻转，会让 row4 腕 roll 出现 C1 尖点（实测 q'' 8.6 rad/s²）；
  线性场下同一行 q'' 0.02，整条轨迹 1.67（14 cm 枪口口径；11.62 cm 版为 1.55）。
- `53` 的沉积模型：斜喷足迹椭圆（长轴 1/cosθ）+ 通量 cosθ/d²，D95 0.111 m @0.43 m。
- MuJoCo 原生窗口需 `source /home/xx/yxc/idea/driver-compat/env.sh` +
  `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe`。
