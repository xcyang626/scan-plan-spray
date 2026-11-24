# 天工3 墙面喷涂：最终策略 + 墙面轨迹（2026-11-24）

## 内容

| 路径 | 说明 |
|---|---|
| `policy/actor.pt` | SuperMimic 策略（proprio 观测，10 帧历史，31 维动作，50 Hz） |
| `policy/world_model.pt` | 可微世界模型（交互回放/继续训练需要） |
| `policy/critic.pt` | 价值网络 |
| `policy/policy_motion.onnx` | 策略 ONNX（motion 任务槽） |
| `policy/policy_velocity*.onnx` | 其它任务槽的 ONNX 导出 |
| `policy/policy_cfg.json` | 观测维度/频率/算法口径 |
| `trajectory/wall_path.csv` | **喷嘴在墙面上的轨迹**（逐帧：xyz、墙面 u/v、α、站距、行号、方向） |
| `trajectory/wall_path.npz` | 同上，numpy 格式 |
| `trajectory/wall_path.png` | 墙面路径图 + α/站距时序 |
| `trajectory/plan/` | 规划器原始计划（436 个路径点 / 228.3 s + meta） |
| `trajectory/motion/` | 转好的 31 关节动作库（11417 帧 / 228.32 s / 50 Hz + meta） |
| `configs/` | 奖励、站姿、训练配置 |

## 任务几何（本策略对应）

- 墙面 x = 0.70 m；喷嘴距墙水平 **0.35 m**（喷嘴 x = 0.35），枪轴朝外 +x；
- 喷涂覆盖 **0.7 m（y）× 1.0 m（z）**：y∈[0.045, 0.756]，
  z∈[0.559, 1.585]，11 行 @0.10 m，横/竖交替；
- 低行屈膝、高行站直：pelvis 0.81→0.995（腿 IK 闭环）；
- 人类化限位：肘 pitch ∈[-120°,+5°]、肘 yaw ±90°、腕 pitch ±60°、腕 roll ±90°；
- 安全约束：喷嘴离墙 <5 cm 终止；α<45°（枪内翻/过度倾斜）终止。

轨迹统计：11417 帧 / 228.32 s；站距均值 0.3498 m；
α mean 89.87° / min 87.49°。

## 怎么用

完整运行需要本仓库（`t3_spray_supermimic_fullbody_20261123/`）与 `.venv`：

```bash
# 交互回放（MuJoCo 窗口；本机需 source driver-compat/env.sh，脚本已自动处理）
bash setup/run_play.sh --checkpoint <本目录>/policy \
  --motion-file "$PWD/motion_lib/pilot/plan_0p7x1p0_35cm.npz"

# 指标复评（喷嘴误差/α 合规/站距/平滑/稳定）
bash setup/run_eval.sh --checkpoint <本目录>/policy --steps 1500 --num-envs 4
```

> 注：`run_*` 脚本按训练目录读取 `actor.pt`/`world_model.pt`，本包就是该目录的拷贝。

## 训练与复评摘要

- 训练：300k iteration / 512 env / proprio+H10，用时 2 h 00 m 44 s；
- 训练末段：episode 1479/1500（30 s 不摔）、mean reward 220、α≥60° 100%；
- 复评（1500 步 × 4 env，含 RSI 关节噪声）：喷嘴误差 mean 56 mm / p95 135 mm，
  α min 77°、≥60° 100%，站距 0.320 m，0 摔倒；
- **关闭 RSI 关节噪声（干净起始）：喷嘴误差 mean 25 mm / p95 35 mm，站距 0.343 m**。
