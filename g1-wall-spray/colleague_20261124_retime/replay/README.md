# MuJoCo 回放 / 视频（重定时轨迹）

用的是本仓库的 `models/tiangong3_airbrush_mjcf/tiangong3_airbrush_scene.xml`（与同事 URDF 同源、同 31 关节顺序），
在 `scene.py` 里加了：

- `pelvis_to_world_joint` 自由关节（同事 HDF5 的 qpos 就是 7+31=38 维），可以直接喂 `qpos`；
- 墙面 box：`x=1.45`，覆盖同事的作业矩形；
- meshdir 改成绝对路径，临时 XML 写到 `/tmp/t3_retime_replay.xml`，不动仓库模型。

## 交互查看（实时 1x）

```bash
cd colleague_20261124_retime/replay
DISPLAY=:0 ~/miniconda3/envs/mujoco/bin/python play.py            # 33–137 s 循环
DISPLAY=:0 ~/miniconda3/envs/mujoco/bin/python play.py --start 0 --end 170 --no-loop
```

绿点 = 当前枪口，红点 = 墙面落点，黄点串 = 喷射射线（仅 `spray_on` 时画）。

## 渲染成同事那种视频

先准备 HUD/qpos（需要 h5py，用 isaaclab 环境）：

```bash
~/miniconda3/envs/isaaclab/bin/python prep_qpos.py    # 38 维 qpos @100 Hz
~/miniconda3/envs/isaaclab/bin/python prep_hud.py     # HUD 数组 @100 Hz
```

再离屏渲染 + ffmpeg（mujoco 环境）：

```bash
MUJOCO_GL=egl ~/miniconda3/envs/mujoco/bin/python render_video.py
# 输出 ../retimed_simulation_4x.mp4：960x540, 30 fps, 4x, H.264
# 预览单帧：--preview --at 100
```

HUD 内容：阶段/喷枪状态/时间、骨盆实际/目标、枪口-落点距离与夹角、软管姿态（roll/腕下距离）、
右臂肩/肘/腕角、墙面速度与 TCP；右侧是**累计沉积**面板（同一高斯模型，按 1 s 快照累积），
白框是同事的作业矩形。4x 回放，和同事 `simulation.mp4` 的模式一致。

## 说明

- 这是**运动学回放**：每帧直接设 `qpos`（含自由基座），不跑物理；同事原轨迹本身就是固定脚/STAND 辅助下的仿真结果。
- `qpos_retimed_100hz.npz` 由 `prep_qpos.py` 用重定时 HDF5 的 `time_warp_original_s` 把原 1 kHz qpos 重采样得到；
  首末帧与原始一致。
- 模型是本地 MJCF，不是同事那份 `robot.xml`（他机器上的文件没随包给）；关节名/顺序一致，视觉上气刷工具在右腕。
