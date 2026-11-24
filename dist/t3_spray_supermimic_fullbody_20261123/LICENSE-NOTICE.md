# 第三方许可与来源

## SuperMimic

- 论文：Qiayuan Liao et al., “SuperMimic: Scaling Humanoid Whole-Body Control with
  One Differentiable World Model”, CoRL 2026, arXiv:2610.28480.
- 代码：https://github.com/HybridRobotics/supermimic
- 许可：Apache License 2.0（见 `vendor/supermimic/LICENSE`）。
- 本包 `vendor/supermimic/` 是 commit `5fb92297ab4fe3d86629d9f0c635334791bb0d5f`
  的快照（未包含 `.git`）。

## mjlab / mjlab_research

- https://github.com/mujocolab/mjlab
- https://github.com/HybridRobotics/mjlab_research
- 许可：Apache License 2.0。
- 本包未随附 `mjlab_research`；用 `setup/clone_official.sh` 获取。

## 天工3 资产与规划器

- `g1-wall-spray/`、`tiangong3_urdf/` 来自项目内部工作区。
- 天工3 的 URDF/MJCF/mesh 版权归原厂商/项目方；对外发布或商用前请确认许可。
- 本包只用于内部研究与迁移，不构成再分发授权。

## 本项目代码

- `supermimic_t3/`、`setup/`、`PLAN.md` 等新增代码沿用 `scan-plan-spray` 的 MIT 许可
  （见仓库根 `LICENSE`）。
