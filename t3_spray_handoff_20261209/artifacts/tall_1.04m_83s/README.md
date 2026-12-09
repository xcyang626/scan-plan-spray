# 1.04 m 高版 / 83 s（80 s 目标，0.8 s 换行）

## 参数

| 项 | 值 |
|---|---:|
| 面板 | 0.90 × 1.04 m（y −0.70…+0.20，z 0.58…1.62） |
| 喷嘴扫掠 | 0.74 × 0.92 m（y −0.62…+0.12，z 1.56…0.64） |
| 行数 / 行距 | 11 / 0.092 m |
| 站高 | 0.848 → 0.695 m |
| 喷涂 / 总时间 | **83.12 / 109.12 s**（目标 80 s；66 等剂量多 3.1 s） |
| 帧数 | 5457 / 50 Hz |
| 行时 | 8.09 / 6.52 … 6.52 / 8.09 s |
| 行速 | 9.15–11.35 cm/s |
| 换行 | **0.8 s**（10 次，原 1.0 s） |
| 关节峰值 | vmax 0.605 rad/s，amax **3.49 rad/s²**（4.0 的 87%） |
| IK 复核 | 行误差 0.81 mm，喷轴 0.06° |
| 面板 CV / 内缩 CV | 0.240 / 0.104 |
| 行内 (max−min)/mean | **13.3–16.9%** |
| 行中心相对剂量 | 0.52×（相对 0.80 m 现役包） |

## 文件

- `tiangong3_joint_trajectory_10.csv`：72 平滑后的最终轨迹（含起停段）
- `timing.json`：71 输出（spray 9.7–92.82，duration 109.12）
- `wide_metrics.json` / `wide_deposition.png`：沉积指标/热图
- `wide_plan.npz`：52 的原始规划（80 s、0.8 s 换行）

## 生成命令

```bash
$PY scripts/52_generate_wide.py --out-dir out/t80 --rows 11 \
  --z-top 1.56 --z-bottom 0.64 --theta-deg 18 --spray-s 80 --turn-s 0.8
$PY scripts/66_optimize_wide_times2.py --npz out/t80/wide_plan.npz --out-dir out/t80_opt
$PY scripts/71_add_holds.py --csv out/t80_opt/tiangong3_joint_trajectory_10.csv \
  --timing out/t80_opt/timing.json --out-dir out/t80_hold
$PY scripts/72_smooth_apply.py --csv out/t80_hold/tiangong3_joint_trajectory_10.csv \
  --npz out/t80/wide_plan.npz --timing out/t80_hold/timing.json \
  --out out/t80_final/tiangong3_joint_trajectory_10.csv --window 7
$PY scripts/53_wide_deposition.py --csv out/t80_final/tiangong3_joint_trajectory_10.csv \
  --out-dir out/t80_dep --on 9.7 --off 92.82 --heatmap \
  --row-z 1.56 1.468 1.376 1.284 1.192 1.100 1.008 0.916 0.824 0.732 0.640 \
  --panel-z 0.58 1.62
```

## 注意

- 66 的行驶时间下限已从 8 s 放宽到 5 s；否则 80 s 目标会被 8 s 下限顶到 100 s。
- 硬压到 80.0 s 会让行间剂量 max/min 从 1.024 升到约 1.09；83.1 s 是等剂量后的结果。
- 行速 11 cm/s 使行端调制 13–17%，膜厚只有 151 s 档的 0.52×；保膜厚需把泵流量提约 1.9 倍。
- 0.8 s 换行已接近动态上限（amax 3.49/4.0），不要再缩短换行。
