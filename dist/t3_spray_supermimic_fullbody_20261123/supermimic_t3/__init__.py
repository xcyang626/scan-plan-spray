"""天工3 全身喷涂 · SuperMimic 适配包.

这个包不复制 SuperMimic 的训练算法，只提供：
- 天工3 的 mjlab 资产/环境配置；
- 喷涂奖励（env 与 world-model 双写）；
- 规划器 npz -> mjlab motion 的转换；
- 评估与部署适配。

依赖：
- 训练：vendor/supermimic + vendor/mjlab_research（见 setup/）
- 资产检查/动作库转换：numpy + mujoco（不需要 mjlab）
"""

__version__ = "0.1.0"
