# 模型改动清单（2026-12-02）

## 1. URDF `tiangong3.urdf`

文件：`models/tiangong3.urdf`（原仓库 `tiangong3_urdf/urdf/tiangong3.urdf`）
备份：`models/tiangong3.urdf.bak_before_toolfix_20261202`

`right_nozzle_joint`（fixed，parent `wrist_roll_r_link`）：

| 项 | 训练占位（旧） | 气刷/杯中面（中间版） | **最终（14 cm 枪口）** |
|---|---|---|---|
| origin xyz | `0 0.10 0` | `-0.075 0 -0.1162` | **`-0.075 0 -0.14`** |
| 含义 | 世界 +y 方向 | 腕心下方 11.62 cm、向后 7.5 cm | **腕心下方 14.0 cm、向后 7.5 cm** |
| 喷雾轴 | −z（占位） | −z | −z |

`right_nozzle_link`：

- inertial origin `0.0375 0 0.07`（link 系，腕心 → 枪口的枪身中点）
- visual 1：cylinder r=0.012、length=0.1588，origin `0.0375 0 0.07`，rpy `0 0.491 0`（枪身）
- visual 2：cylinder r=0.014、length=0.06，origin `0 0 0.03`（喷嘴体）
- visual 3：sphere r=0.008，origin `0 0 0`，橙色（喷嘴点标记）
- collision：cylinder r=0.014、length=0.06，origin `0 0 0.03`

> 14 cm 的假设：腕心沿 −z 到枪口（杯中面 0.1162 + 枪管 0.024）。如果现场 14 cm 是从法兰端面起算，应改为 `-0.184`；当前按用户“枪轴中心/枪口”口径。

## 2. MJCF（5 个文件，全部同步）

`models/mjcf/` 下：

- `tiangong3_training.xml`
- `tiangong3_airbrush_scene_gun90.xml`
- `tiangong3_airbrush_scene.xml`
- `tiangong3_raw.xml`
- `tiangong3_scene.xml`

每个文件的 `right_nozzle_link`：

```xml
<body name="right_nozzle_link" pos="-0.075 0 -0.14">
  <geom type="mesh" mesh="airbrush_fixed" ... pos="0.075 0 0.096" />
  <site name="nozzle_site" pos="0 0 0" euler="0 0 0" size="0.008" .../>
</body>
```

- body pos：`-0.14`（旧 `-0.1162`/占位）
- site pos：`0 0 0`（旧 `0 0.075 -0.0722` 之类的场景偏移）
- mesh geom pos：`0.075 0 0.096`（让枪口端面落在 site 上）
- raw/scene 的视觉杆：`pos="0.0375 0 0.07" euler="0 0.491 0" size="0.012 0.0794"`

验证：URDF FK 与 MuJoCo `nozzle_site` 在 t=9.7/60/138 s 三点均为 **0.00 mm / 0.000°**。
枪口特写（红点=site，绿线=轴）在 `artifacts/deploy_0.80m/.../gun_closeup.png`。

## 3. `reward.json`

文件：`models/reward.json`（原 `supermimic_t3/configs/reward.json`）

```json
"nozzle_offset_wrist": [-0.075, 0.0, -0.14]
```

旧值依次为 `[0,0.1,0]`（训练占位）→ `[-0.075,0,-0.1162]`（气刷/杯中面）→ 当前。

## 4. 尚未同步的旧产物

| 产物 | 状态 |
|---|---|
| v3 7 行 0.565×0.60 部署包 | 仍是气刷口径 `(0,-0.075,-0.1162)`；如需使用，用 `-0.075,0,-0.14` 重算 |
| v2 训练 `motion_lib/pilot/*.npz` | 仍是 `(0,0.1,0)` |
| v2 RL policy | 用旧 offset 训练；上机前需同步并重训/复评 |
| 本交接包内 0.80 m / 1.04 m 轨迹 | 已全部用 14 cm 口径 |

## 5. 腿链高度（膝伸直）

URDF/MJCF 腿链偏置：

- pelvis → hip_pitch：`-0.11847`
- hip_pitch → knee_pitch：`-0.30599`
- knee_pitch → ankle_pitch：`-0.4`
- ankle_pitch → 足底最低点：`0.17468`（MJCF 足 collision 网格实测）

合计骨盆高度 **0.9991 m**（所有腿关节 0、脚底贴地）。
当前动作站高 0.850 → 0.848 → 0.695，即起始约 15 cm 膝弯，不是深蹲。

## 6. 关节限位口径

- 计划内腰 roll/pitch 限 ±10°（0.175 rad），腰 yaw ±60°
- 肩 roll 生成上限 0.30（URDF 标称 0.192；现役包与高版都会用到 0.300）
- 其余按 URDF/MJCF
- 上机前 `check + dry`，确认实机肩/腰方向与限位；若方向相反，把对应关节列取反
