# 环境与路径

## 1. 本机原始路径（脚本里出现过的绝对路径）

| 用途 | 路径 |
|---|---|
| 重建工作区 | `/home/xx/yxc/colleague_rebuild_20261202` |
| 天工3 训练/模型仓库 | `/home/xx/yxc/t3_spray_supermimic_fullbody_20261123` |
| Python venv | `/home/xx/yxc/t3_spray_supermimic_fullbody_20261123/vendor/supermimic/.venv/bin/python` |
| URDF | `/home/xx/yxc/t3_spray_supermimic_fullbody_20261123/tiangong3_urdf/urdf/tiangong3.urdf` |
| MJCF | `/home/xx/yxc/t3_spray_supermimic_fullbody_20261123/g1-wall-spray/models/tiangong3_mjcf/*.xml` |
| 沉积场景 | `40_mujoco_deposition.py` 的 `SCENE` 指向 `.../tiangong3_airbrush_scene_gun90.xml` |
| 项目记忆 | `/home/xx/.zcode/cli/memories/projects/yxc-ea4e04c3d3946fb6/memory/` |

换机器后有两种做法：

1. **省事**：把 t3 仓库也放到 `/home/xx/yxc/t3_spray_supermimic_fullbody_20261123`，`colleague_rebuild_20261202` 放到 `/home/xx/yxc/colleague_rebuild_20261202`，脚本里的绝对路径不用改。
2. **改路径**：至少改 `scripts/40_mujoco_deposition.py` 的 `SCENE`，以及 MJCF `<compiler meshdir="...">` 指向真实 `meshes/`。`T3_URDF`/`PYTHONPATH` 用环境变量传，不需要改脚本。

## 2. 环境变量

```bash
export T3_URDF=/path/to/tiangong3.urdf
export PYTHONPATH=$PWD/scripts:/path/to/t3_spray_supermimic_fullbody_20261123/g1-wall-spray/scripts
```

`tiangong3_kinematics.py` 从 `T3_URDF` 解析喷嘴偏置；`ik2.py` 依赖它。
`52/66/71/72/53/67` 只依赖 numpy/scipy/mujoco/matplotlib/PIL。

## 3. Python 依赖（venv 已装）

- numpy, scipy
- mujoco（Python 绑定）
- matplotlib
- Pillow
- （`30_check_deploy_action.py`/`make_stand_arm_100_action.py` 只用标准库）

## 4. MuJoCo 原生窗口（本机必须软件 GL）

本机（NVIDIA + 驱动兼容层）直接开窗口会 `GLX BadValue / gladLoadGL`，必须：

```bash
source /home/xx/yxc/idea/driver-compat/env.sh
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
export LIBGL_ALWAYS_SOFTWARE=1
export GALLIUM_DRIVER=llvmpipe
```

退出用 `os._exit` 防核心转储（`53_wide_deposition.py --view` 已处理）。
无头环境用 `--heatmap`/`--still`，不需要窗口。

## 5. 仿真/验证命令

```bash
PY=/path/to/.venv/bin/python
cd /path/to/t3_spray_handoff_20261209

# 0.80 m 现役包
$PY scripts/53_wide_deposition.py \
  --csv artifacts/deploy_0.80m/colleague_base100_ik_wide_deploy_20261202/tiangong3_joint_trajectory_10.csv \
  --out-dir /tmp/dep080 --view --start 0 --end 144.78 --on 9.7 --off 128.48 --speed 1.0

# 1.04 m / 151 s 高版
$PY scripts/53_wide_deposition.py \
  --csv artifacts/tall_1.04m_151s/tiangong3_joint_trajectory_10.csv \
  --out-dir /tmp/dep151 --view --start 0 --end 176.92 --on 9.7 --off 160.62 --speed 1.0

# 1.04 m / 83 s 高版
$PY scripts/53_wide_deposition.py \
  --csv artifacts/tall_1.04m_83s/tiangong3_joint_trajectory_10.csv \
  --out-dir /tmp/dep83 --view --start 0 --end 109.12 --on 9.7 --off 92.82 --speed 1.0
```

热图/静图把 `--view --start ... --end ...` 换成 `--heatmap` 或 `--still --still-t 60`。
11 行高版热图需要显式传行 z 和面板 z：

```bash
--row-z 1.56 1.468 1.376 1.284 1.192 1.100 1.008 0.916 0.824 0.732 0.640 \
--panel-z 0.58 1.62
```

## 6. 上机环境（部署包内）

- ROS 2 Jazzy + `/opt/sprayer_sdk/current/bin/env.sh`
- `run_one_pass.sh` 调用 `66_prepend_pose_approach.py`、`30_check_deploy_action.py`、`play_stand_arm_json.py`
- 喷涂机 Modbus TCP：`192.168.2.1:502`
- 现场顺序：`probe → check → dry → glue → paint`，或 `two`
- 物理急停优先；`--execute` 由现场发起

## 7. 模型自检

```bash
# URDF 与 MJCF 喷嘴世界坐标对齐（0 mm/0°）
$PY - <<'PY'
import numpy as np, mujoco, sys
sys.path.insert(0,'scripts')
import ik2
m=mujoco.MjModel.from_xml_path('models/mjcf/tiangong3_training.xml')
d=mujoco.MjData(m); mujoco.mj_forward(m,d)
sid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_SITE,'nozzle_site')
print('MJCF site', d.site_xpos[sid])
print('URDF tool', np.array([-0.075,0,-0.14]))
PY
```

（MJCF 需要 `meshdir` 指到真实 meshes；否则先按第 1 节改路径。）
