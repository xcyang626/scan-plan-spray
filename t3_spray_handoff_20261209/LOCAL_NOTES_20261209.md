# 本机接手记录（2026-12-09，yang 工作站）

交接包原始校验：`sha256sum -c SHA256SUMS.txt` 全部通过（0 失败）。

## 已做的本机适配

1. **meshes 接通**：交接包不含网格。已建软链
   `models/mjcf/meshes -> /home/yang/桌面/scan-plan-spray/dist/t3_spray_supermimic_fullbody_20261123/g1-wall-spray/models/tiangong3_mjcf/meshes`
   （该目录 39 个 STL 全齐，含 `airbrush_fixed.STL`）。
2. **SCENE 可移植**：`scripts/40_mujoco_deposition.py` 的 `SCENE` 改为读环境变量
   `T3_SCENE`，缺省指向本包 `models/mjcf/tiangong3_airbrush_scene_gun90.xml`。
   原机绝对路径已不再需要。
3. **Python 环境**：本机用 `~/miniconda3/envs/isaaclab/bin/python`
   （numpy/scipy/matplotlib/PIL/**mujoco 4.0.1** 都在；`mujoco` 环境反而缺 scipy/matplotlib）。
   需 `T3_URDF=<本包>/models/tiangong3.urdf`，
   `PYTHONPATH=<本包>/scripts:/home/yang/桌面/scan-plan-spray/g1-wall-spray/scripts`
   （`tiangong3_kinematics.py` 在前者里没有，在后者的 scripts 里）。

## 本机复现结果（与交接包数字一致）

| 验证 | 结果 |
|---|---|
| 0.80 m 包 `30_check` | **GO**，7240 步 / 144.78 s，vmax 0.538 |
| 0.80 m 沉积热图 | 面板 CV **0.280**，内缩 CV **0.116**，9 行行内 6.2–7.6% |
| 151 s 高版沉积热图 | 面板 CV **0.270**，内缩 CV **0.118**，11 行逐行数字与 `wide_metrics.json` 一致 |

## 新增交付：151 s 高版可上机包

- 装配脚本：`scripts/77_assemble_tall.py`（67 的旁路版本，67/0.80 m 未改）。
- 输出：`artifacts/deploy_1.04m_151s/`
  - `colleague_base100_ik_wide_tall_deploy_20261209/`（动作 + 两遍 timeline + README）
  - `ik_wide.sh` / `sync_ik_wide.sh` / `README.md`
- tar：`artifacts/colleague_base100_ik_wide_tall_deploy_20261209.tar.gz`（938 KB）
- sha256：`ed77f3239b4409fd58585fe521286632873d646f56c9d93a000e92da03824dfe`
- 动作：8847 步 / 50 Hz / 176.92 s，pass-through；`30_check --stand-height 0.85` **GO**。
- 时间轴：胶水 9.70 s 开；涂料 lead 3 s → 6.70 s 开；两遍 160.62 s 关。
- `run_one_pass.sh` 里“128.48 s 关喷”的旧注释已改成按 timeline（160.62 s）。

## 未做 / 待现场

- 未上机；`--execute` 仍由现场发起，先 `probe → check → dry`。
- 肩 roll 0.300 是扩展限位（URDF 标称 0.192），高版右边缘会用到。
- 83 s 激进档未打包（动态可行但行内 13–17%、膜厚 0.52×）。
