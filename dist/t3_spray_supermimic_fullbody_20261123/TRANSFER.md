# 迁移到另一台电脑

## 1. 打包

```bash
cd /home/yang/桌面/scan-plan-spray/dist
tar -czf t3_spray_supermimic_fullbody_20261123.tar.gz t3_spray_supermimic_fullbody_20261123
sha256sum t3_spray_supermimic_fullbody_20261123.tar.gz > t3_spray_supermimic_fullbody_20261123.tar.gz.sha256
ls -lh t3_spray_supermimic_fullbody_20261123.tar.gz*
```

## 2. 传输

```bash
scp t3_spray_supermimic_fullbody_20261123.tar.gz* user@target:/path/
# 或 U 盘/移动硬盘
```

## 3. 目标机要求

| 项 | 要求 |
|---|---|
| OS | Ubuntu 22.04/24.04（与 mjlab/MuJoCo Warp 兼容） |
| GPU | NVIDIA，>= 16 GB 显存（本包按 512–1024 envs 设计；H100/A100 可上 4096） |
| 驱动 | 支持 CUDA 12.x；`nvidia-smi` 正常 |
| Python | 官方 SuperMimic 要求 3.13；用 `uv` 自动建 venv |
| 磁盘 | 解包后约 1 GB（含 mjlab_research 和训练日志另算） |
| ROS 2 | 只有实机部署需要：Jazzy + `ros2_bridge_msgs` + 喷涂 SDK |
| 网络 | `uv sync` 和 `git clone` 需要；离线时从另一台机器拷 `vendor/mjlab_research` 和 uv 缓存 |

## 4. 解包与自检

```bash
sha256sum -c t3_spray_supermimic_fullbody_20261123.tar.gz.sha256
tar -xzf t3_spray_supermimic_fullbody_20261123.tar.gz
cd t3_spray_supermimic_fullbody_20261123
python setup/verify_assets.py
```

`verify_assets.py` 不需要 mjlab；它检查 URDF/MJCF/plan/motion。全过再做下一步。

## 5. 官方依赖

包内已带 `vendor/supermimic` 快照（commit `5fb92297`）和 `vendor/mjlab_research`（73M）。
不需要再 clone；直接：

```bash
bash setup/setup_env.sh
```

`uv sync` 仍需要网络下载 Python 3.13/依赖；离线时把 `~/.cache/uv` 一并拷过去。

国内网络：

```bash
export https_proxy=http://127.0.0.1:7897 http_proxy=http://127.0.0.1:7897
bash setup/clone_official.sh
```

**离线：**

从另一台已经能跑 SuperMimic 的机器拷贝整个 `vendor/mjlab_research` 目录到本包
`vendor/` 下；再把 `~/.cache/uv` 一并拷过去，`uv sync` 才能离线完成。

## 6. 打补丁与训练

```bash
bash setup/apply_t3_patch.sh
bash setup/run_train.sh SuperMimic-Spray-T3 \
  --num-envs 512 \
  --motion-file motion_lib/pilot/plan_baseline.npz \
  --runner.max-iterations 30000
```

训练日志默认在 `vendor/supermimic/logs/`（以官方版本为准）。

## 7. 第一次上目标机的检查清单

- [ ] `nvidia-smi` 正常，显存 >= 16 GB
- [ ] `python setup/verify_assets.py` 全过
- [ ] `python setup/smoke_test.py` 全过（短计划转换 + 资产 import）
- [ ] `bash setup/clone_official.sh` 拿到 `mjlab_research`
- [ ] `bash setup/setup_env.sh` 的 `uv sync` 成功
- [ ] `bash setup/apply_t3_patch.sh` 已打补丁
- [ ] 训练命令能启动，前 10 个 iteration 有 loss/return 输出
- [ ] 显存不够时降到 256 envs / hidden 512 / batch 512

## 8. 实机前

- [ ] 读完 `supermimic_t3/deploy/full_body_topics.md`
- [ ] 确认走 B（上半身蒸馏）还是 A（全身低层通道）
- [ ] `upper_body_adapter.py --check-only` 通过
- [ ] `play_stand_arm_json.py ... --check-only` 通过
- [ ] 现场监护 + 实体急停 + 喷料关闭
