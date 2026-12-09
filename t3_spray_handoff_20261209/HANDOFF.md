# 天工3 喷涂轨迹 IK 重建 · 交接包（2026-12-09）

这个包把 2026-12-02 到 12-09 这轮“同事遥操喷涂包 → 真机 URDF IK 重建 → 广域斜喷 → 14 cm 枪口 → 两遍喷涂 → 高版/80 s 验证”的全部产物、脚本、模型修改和对话记录放在一起，换机器后按本文件即可接着做。

## 1. 当前状态（先看这里）

### 1.1 已经验证、可直接上机的包

**0.90 × 0.80 m / 9 行 / 喷涂 118.8 s**：

- 目录：`artifacts/deploy_0.80m/`（外层是部署根目录，里面 `colleague_base100_ik_wide_deploy_20261202/` 才是动作包）
- tar：`artifacts/colleague_base100_ik_wide_deploy_20261202.tar.gz`（1.03 MB）
- sha256：`28542b788149847a4a280993b39a0edd873b11095d4c6b9524a109c5ee64f124`
- 口径：站位 1.0 m、喷距 0.43 m、斜喷 α 66–90°、14 cm 旧枪（腕系喷嘴点 `(-0.075, 0, -0.14)`）
- 两遍：胶水 9.7 s 开（只开 A/B），涂料 6.7 s 提前 3 s 开（絮状物输送延迟），128.48 s 关；第二遍不重跑 66/30
- 跟踪/首帧精度限制器关闭（`--tracking-report-only --initial-report-only`，只告警不中断）
- 起步：66 回位 20 s min-jerk + 1 s 保持；播放器 `--start-approach-s 0`；66 对开机 stand 高度为 0 的异常有保护
- 指标：vmax 0.538 rad/s、amax 1.67 rad/s²；行内 0.46 mm / 0.03°；沉积面板 CV 0.280、内缩 0.116、行间 1.045、行内 6.2–7.6%
- `30_check`：**GO**

### 1.2 已验证、尚未打包的“高版”

**0.90 × 1.04 m / 11 行**，喷嘴扫掠 z 1.56→0.64（原 1.44→0.76），站高仍 0.848→0.695。两个时间档：

| | 151 s 档（推荐） | 83 s 档（80 s 目标） |
|---|---:|---:|
| 喷涂 / 总时间 | 150.9 / 176.9 s | 83.1 / 109.1 s |
| 行时 | 15.15/12.26…/15.15 s | 8.09/6.52…/8.09 s |
| 行速 | 4.88–6.04 cm/s | 9.15–11.35 cm/s |
| 换行 | 1.0 s | **0.8 s** |
| vmax / amax | 0.605 / 2.09 | 0.605 / **3.49**（4.0 的 87%） |
| 面板 CV / 内缩 CV | 0.270 / 0.118 | **0.240 / 0.104** |
| 行内 (max−min)/mean | **5.4–6.7%** | 13.3–16.9% |
| 行中心相对剂量 | 0.97× | 0.52× |
| IK 行误差 / 喷轴 | 0.43 mm / 0.03° | 0.81 mm / 0.06° |

- 151 s 档：+30% 面积、膜厚基本不变、行内均匀性比现役 0.80 m 还好；代价是时间 +22%。
- 83 s 档：动态可行（amax 3.49 < 4.0），但行速 11 cm/s 让行端调制到 13–17%，且膜厚只有 0.52×；要保膜厚需把泵流量提约 1.9 倍。
- 结论：**扩大范围用 151 s 高版；80 s 是动态上限附近的激进档，均匀性明显变差。**
- 验证文件在 `artifacts/tall_1.04m_151s/`、`artifacts/tall_1.04m_83s/`。

### 1.3 结论性发现

1. 同事包 README 的 56.5×60 cm / 10 cm 是**喷幅覆盖后的面板**，喷嘴实际扫掠只有 0.35×0.415 m、7 行平均行距 0.069 m。
2. 原轨迹抖动来源：行内 z 起伏 17–49 mm、x 起伏 39–50 mm、轴偏 7–27°、amax 8.4 rad/s²；IK 重建后行内 0.0–0.01 mm、轴 0°。
3. 广域斜喷用**线性倾斜场** `a=normalize(1, K(y-yc), K(z-zc))`；不要改回径向 `(y-yc,z-zc)/r`，径向在面板中心方向翻转会让 row4 腕 roll 出现 C1 尖点（q'' 8.6 rad/s²）。
4. 膝关节伸直时骨盆高度 **0.999 m**（腿链 0.11847+0.30599+0.4 + 足底 0.17468）。但**站到 1.0 m 不会扩大范围**：右边缘 y=+0.12 的肩 roll 在 pz=1.0 时正好顶到 0.30 扩展限位，pz=0.848 时余量 0.074。范围增加靠的是现有蹲姿计划的可达余量，不是站高。
5. 喷涂时间是絮状物从搅拌机到喷头的输送延迟，涂料遍必须提前 3 s 开泵；MuJoCo 沉积模型假设“开泵即出料”，lead=3 的图会把预充段也算成涂料，不能据此去掉提前量。
6. 换行从 1.0 s 加到 0.8/0.7 s：行内 max-min 改善（6–7.6%→4.2–6.0%/3.3–5.2%），但面板/内缩 CV 变差（0.280/0.116→0.290/0.127→0.295/0.133），因为拐角料在补边缘。现役包保留 1.0 s。

## 2. 待你决定 / 下一步

1. **选哪一版上机**：
   - 保守：现役 0.80 m / 118.8 s 包（已齐）。
   - 扩范围：151 s 高版（0.90×1.04 m，+30%，均匀性持平或更好）。
   - 激进：83 s 高版（80 s 目标，行内 13–17%，膜厚 0.52×）。
2. 选 151 s 高版的话，需要把 `52/66/71/72/53/67` 的 11 行参数固化成包；当前工具已支持动态行数（66/72 从 npz 读，53 用 `--row-z/--panel-z`），67 的 README 仍是 0.80 m 文案，需要改。
3. **肩 roll 0.30** 是扩展限位（URDF 标称 0.192）；现役包和 151 s 高版都会用到。上机前必须 `check + dry` 确认实机肩/腰方向与限位。
4. 两遍喷涂的涂料提前量 3 s 在 `spray_timeline_paint.json` 的 `lead_s`/`events` 里；现场按首行厚薄调。
5. 尚未同步的旧产物（本包未包含）：
   - v3 7 行 0.565×0.60 包仍是气刷口径 `(0,-0.075,-0.1162)`；
   - v2 训练的 `motion_lib/pilot/*.npz` 和旧 policy 仍是 `(0,0.1,0)`；
   - 如要上机/复评，需同步 14 cm offset 并重训/重算。

## 3. 包内文件地图

```
t3_spray_handoff_20261209/
├── HANDOFF.md                     # 本文件
├── ENVIRONMENT.md                 # 环境、路径、依赖、GL workaround
├── CONVERSATION.md                # 清理后的对话（用户输入 + 助手可见文字）
├── CONVERSATION_FULL.jsonl        # 每条消息 + 工具调用摘要（机器可读）
├── raw/                           # 原始模型 I/O JSONL（含 reasoning/tool 结果，约 11 MB）
├── artifacts/
│   ├── deploy_0.80m/              # 0.80 m 两遍部署包（目录）
│   ├── colleague_base100_ik_wide_deploy_20261202.tar.gz(+sha256)
│   ├── tall_1.04m_151s/           # CSV + timing + metrics + heatmap + npz
│   └── tall_1.04m_83s/            # 同上（80 s 目标）
├── scripts/                       # 全部生成/验证工具（含 52/66/71/72/53/67/74/75）
├── models/
│   ├── tiangong3.urdf             # 14 cm 枪口最终 URDF
│   ├── tiangong3.urdf.bak_before_toolfix_20261202
│   ├── mjcf/*.xml                 # 5 个同步后的 MJCF
│   ├── reward.json                # nozzle_offset_wrist -0.14
│   └── CHANGES.md                 # 模型改动清单/旧值
└── memory/                        # 项目记忆（3 个 md）
```

> 本包**不含** t3 仓库的 `meshes/`（126 MB）和 `meshes_convex/`（3.4 MB）——它们是未修改的机器人网格。MuJoCo 复现时要把 t3 仓库放到原路径，或改 `40_mujoco_deposition.py` 的 `SCENE` 和 MJCF 的 `meshdir`，见 `ENVIRONMENT.md`。部署包本身不依赖这些网格。

## 4. 快速继续

### 4.1 打开 0.80 m 包的仿真

```bash
cd /path/to/t3_spray_handoff_20261209
source /home/xx/yxc/idea/driver-compat/env.sh   # 本机专用；新机器可跳过
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
export LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe
export PYTHONPATH=$PWD/scripts:/path/to/t3_spray_supermimic_fullbody_20261123/g1-wall-spray/scripts
export T3_URDF=$PWD/models/tiangong3.urdf
PY=/path/to/t3_spray_supermimic_fullbody_20261123/vendor/supermimic/.venv/bin/python
$PY scripts/53_wide_deposition.py \
  --csv artifacts/deploy_0.80m/colleague_base100_ik_wide_deploy_20261202/tiangong3_joint_trajectory_10.csv \
  --out-dir /tmp/dep_view --view --start 0 --end 144.78 --on 9.7 --off 128.48 --speed 1.0
```

> `40_mujoco_deposition.py` 的 `SCENE` 是绝对路径；换机器后要么把 t3 仓库放到同一路径，要么改 `SCENE` 指向 `models/` 里的 MJCF（MJCF 的 meshdir 也需指到原 meshes 目录）。

### 4.2 重跑/改参数

```bash
cd /path/to/t3_spray_handoff_20261209
export PYTHONPATH=$PWD/scripts:/path/to/t3_spray_supermimic_fullbody_20261123/g1-wall-spray/scripts
export T3_URDF=$PWD/models/tiangong3.urdf
PY=.../python

# 9 行 0.80 m（现役）
$PY scripts/52_generate_wide.py --out-dir out/w80 --theta-deg 18
$PY scripts/66_optimize_wide_times2.py --npz out/w80/wide_plan.npz --out-dir out/w80_opt
$PY scripts/71_add_holds.py --csv out/w80_opt/tiangong3_joint_trajectory_10.csv \
  --timing out/w80_opt/timing.json --out-dir out/w80_hold
$PY scripts/72_smooth_apply.py --csv out/w80_hold/tiangong3_joint_trajectory_10.csv \
  --npz out/w80/wide_plan.npz --timing out/w80_hold/timing.json \
  --out out/w80_final/tiangong3_joint_trajectory_10.csv --window 7

# 11 行 1.04 m / 151 s
$PY scripts/52_generate_wide.py --out-dir out/tall151 --rows 11 \
  --z-top 1.56 --z-bottom 0.64 --theta-deg 18 --spray-s 145
$PY scripts/66_optimize_wide_times2.py --npz out/tall151/wide_plan.npz --out-dir out/tall151_opt
# 71/72 同上

# 11 行 / 80 s 目标 / 0.8 s 换行
$PY scripts/52_generate_wide.py --out-dir out/tall80 --rows 11 \
  --z-top 1.56 --z-bottom 0.64 --theta-deg 18 --spray-s 80 --turn-s 0.8
$PY scripts/66_optimize_wide_times2.py --npz out/tall80/wide_plan.npz --out-dir out/tall80_opt
```

### 4.3 打包高版（尚未做）

需要把 `67_assemble_wide.py` 的面板/扫掠/行数文案改成 11 行 0.90×1.04 m，再用它从 151 s 的 final CSV/timing/metrics 生成 action + 两遍 timeline + README + tar。当前 67 只能正确读 CSV/行时（行表按 `len(rt)` 自动），但正文和文件名仍写 0.80 m。

## 5. 关键口径（速查）

| 项 | 0.80 m 现役 | 1.04 m 高版 151 s |
|---|---:|---:|
| 面板 y | −0.70…+0.20 | −0.70…+0.20 |
| 面板 z | 0.70…1.50 | **0.58…1.62** |
| 喷嘴扫掠 y | −0.62…+0.12 | −0.62…+0.12 |
| 喷嘴扫掠 z | 1.44…0.76 | **1.56…0.64** |
| 行数 / 行距 | 9 / 0.085 | **11 / 0.092** |
| 站高 | 0.848→0.695 | 0.848→0.695 |
| 喷距 | 0.43 | 0.43 |
| 倾斜场 | 线性，行边 18°/角 24° | 同 |
| 枪口 | 腕系 (−0.075,0,−0.14) | 同 |
| 喷涂 / 总时间 | 118.8 / 144.8 s | 150.9 / 176.9 s |
| vmax / amax | 0.538 / 1.67 | 0.605 / 2.09 |

## 6. 风险与注意事项

- 肩 roll 0.300 超出 URDF 标称 0.192，现役包和高版都依赖这个扩展限位；实机第一次必须 check + dry。
- 腰 roll/pitch 在计划里限 ±10°（0.175 rad）；高版实测同口径。
- 喷涂机两遍：胶水只开 A/B；涂料加风机+搅拌机+A/B；第二遍直接播原始动作，不重跑 66/30。
- 絮状物输送延迟用 3 s 提前量；关喷时刻 128.48/160.62 s，收臂段可能仍有残料，现场注意。
- MuJoCo 沉积模型不建输送延迟，只看相对均匀性；绝对膜厚需现场流量标定。
- 0.80 m 包的 `stand_waist3axis_live_100` action 已 GO；高版尚未生成 action/30_check。

## 7. 对话与原始记录

- `CONVERSATION.md`：从会话数据库导出的用户输入 + 助手可见文字（26 条用户、38 条助手）。
- `CONVERSATION_FULL.jsonl`：每条消息 + 工具调用名/参数摘要（636 行）。
- `raw/model-io-sess_...jsonl`：ZCode 原始模型 I/O（含 reasoning 和工具结果，约 11 MB，供追溯）。
