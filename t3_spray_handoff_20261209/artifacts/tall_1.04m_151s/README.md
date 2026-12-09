# 1.04 m 高版 / 151 s（推荐扩范围档）

## 参数

| 项 | 值 |
|---|---:|
| 面板 | 0.90 × 1.04 m（y −0.70…+0.20，z **0.58…1.62**） |
| 喷嘴扫掠 | 0.74 × 0.92 m（y −0.62…+0.12，z **1.56…0.64**） |
| 行数 / 行距 | 11 / 0.092 m |
| 站高 | 0.848 → 0.695 m（逐行） |
| 喷距 / 倾斜 | 0.43 m / 线性场，行边 18°、角 24°（α 66–90°） |
| 枪口 | 腕系 (−0.075, 0, −0.14) |
| 喷涂 / 总时间 | **150.92 / 176.92 s** |
| 帧数 / 频率 | 8847 / 50 Hz |
| 行时 | 15.15 / 12.26 … 12.26 / 15.15 s |
| 行速 | 4.88–6.04 cm/s |
| 关节峰值 | vmax 0.605 rad/s（接近段），amax **2.09 rad/s²**（换行） |
| IK 复核 | 行误差 0.43 mm，喷轴 0.03° |
| 面板 CV / 内缩 4 cm CV | 0.270 / 0.118 |
| 行内 (max−min)/mean | 5.4–6.7% |
| 行中心相对剂量 | 0.97×（相对 0.80 m 现役包） |
| 肩 roll / 腰 roll·pitch | +0.300 / ±0.175 rad（10°） |

## 文件

- `tiangong3_joint_trajectory_10.csv`：72 平滑后的最终轨迹（含 2 s 起始站姿、1 s 末行停、8 s 结束保持）
- `timing.json`：71 输出（spray 9.7–160.62，duration 176.92，vmax/amax 为平滑前）
- `wide_metrics.json` / `wide_deposition.png`：MuJoCo 沉积指标/热图
- `wide_plan.npz`：52 的原始规划（q/pz/phase/wall/axis/spray_slice），用于 66/72 复算

## 生成命令

```bash
PY=.../python
$PY scripts/52_generate_wide.py --out-dir out/t151 --rows 11 \
  --z-top 1.56 --z-bottom 0.64 --theta-deg 18 --spray-s 145
$PY scripts/66_optimize_wide_times2.py --npz out/t151/wide_plan.npz --out-dir out/t151_opt
$PY scripts/71_add_holds.py --csv out/t151_opt/tiangong3_joint_trajectory_10.csv \
  --timing out/t151_opt/timing.json --out-dir out/t151_hold
$PY scripts/72_smooth_apply.py --csv out/t151_hold/tiangong3_joint_trajectory_10.csv \
  --npz out/t151/wide_plan.npz --timing out/t151_hold/timing.json \
  --out out/t151_final/tiangong3_joint_trajectory_10.csv --window 7
$PY scripts/53_wide_deposition.py --csv out/t151_final/tiangong3_joint_trajectory_10.csv \
  --out-dir out/t151_dep --on 9.7 --off 160.62 --heatmap \
  --row-z 1.56 1.468 1.376 1.284 1.192 1.100 1.008 0.916 0.824 0.732 0.640 \
  --panel-z 0.58 1.62
```

## 注意

- 尚未生成部署 action / 两遍 timeline；要用 67 打包，需先把 67 的面板/行数文案改成 11 行 0.90×1.04 m。
- 右边缘肩 roll 0.300 是扩展限位（URDF 0.192）；上机前 check + dry。
- 151 s 档的膜厚与现役包基本一致（0.97×）；若要精确一致，可把 spray-s 调到约 155 s。
