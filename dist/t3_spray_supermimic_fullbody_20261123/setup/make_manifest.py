#!/usr/bin/env python3
"""生成 MANIFEST.md + SHA256SUMS（在打包前/后都可跑）."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {"MANIFEST.md", "SHA256SUMS"}


def human(n: int) -> str:
    for unit in ("B", "K", "M", "G"):
        if n < 1024 or unit == "G":
            return f"{n:.1f}{unit}" if unit != "B" else f"{n}B"
        n /= 1024
    return f"{n:.1f}G"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    rows = []
    total = 0
    total_files = 0
    for p in sorted(ROOT.iterdir()):
        if p.name in SKIP:
            continue
        if p.is_dir() and not p.is_symlink():
            size = 0
            files = 0
            for dirpath, dirnames, filenames in os.walk(p, followlinks=False):
                for fn in filenames:
                    fp = Path(dirpath) / fn
                    try:
                        size += fp.stat().st_size
                        files += 1
                    except OSError:
                        pass
            rows.append((p.name + "/", size, files, ""))
            total += size
            total_files += files
        else:
            try:
                size = p.stat().st_size
                rows.append((p.name, size, 1, ""))
                total += size
                total_files += 1
            except OSError:
                pass

    purposes = {
        "PLAN.md": "全身版计划与可行性（核心）",
        "README.md": "包说明/快速开始",
        "TRANSFER.md": "迁移步骤",
        "LICENSE-NOTICE.md": "第三方许可",
        "supermimic_t3/": "T3 资产/环境/奖励/动作库/评估/部署",
        "g1-wall-spray/": "规划器 + MJCF/喷枪 + 代表性 t3_plans + 文档",
        "tiangong3_urdf/": "URDF + 凸包/手部 mesh + 关键参数",
        "vendor/": "官方 SuperMimic + mjlab_research 快照",
        "motion_lib/": "已生成的基线动作（8343 帧 / 166.9 s）",
        "setup/": "环境/补丁/自检/训练入口",
    }

    lines = [
        "# 包清单",
        "",
        f"- 根目录：`{ROOT}`",
        f"- 文件数：{total_files}",
        f"- 总大小：{human(total)}",
        "- 校验：`sha256sum -c SHA256SUMS`（在包根目录执行）",
        "",
        "## 顶层",
        "",
        "| 路径 | 大小 | 文件数 | 用途 |",
        "|---|---:|---:|---|",
    ]
    for name, size, files, _ in rows:
        lines.append(f"| `{name}` | {human(size)} | {files} | {purposes.get(name, '')} |")
    lines += [
        "",
        "## 关键文件",
        "",
        "- `PLAN.md`：全身 31 DoF 计划、奖励、资产、训练、实机路线、风险、工期。",
        "- `supermimic_t3/tasks/env_cfg.py`：T3 tracking + 喷涂奖励。",
        "- `supermimic_t3/tasks/spray_tracking_reward.py`：world-model 奖励双写。",
        "- `supermimic_t3/motion/convert_plan.py`：q10 + 骨盆 -> 全 31 关节 motion。",
        "- `supermimic_t3/deploy/upper_body_adapter.py`：31 关节 -> vendor v3 JSON。",
        "- `setup/verify_assets.py` / `setup/smoke_test.py`：开箱自检。",
        "- `vendor/supermimic/`：官方代码快照（Apache-2.0）。",
        "",
        "## 缺项/目标机补",
        "",
        "- `vendor/mjlab_research/`：官方 SuperMimic 的 mjlab 扩展，已随包；若缺失用",
        "  `setup/clone_official.sh` 拉取。系统自带 mjlab 不够（`MotionLoader` 缺",
        "  `motion_ends`/`body_state`），且旧 conda 的 Warp 1.12.1 与它不兼容。",
        "- 训练日志/checkpoint 不随包；目标机重新训练。",
        "",
    ]
    (ROOT / "MANIFEST.md").write_text("\n".join(lines), encoding="utf-8")

    # SHA256SUMS（不跟随目录软链）
    with open(ROOT / "SHA256SUMS", "w", encoding="utf-8") as f:
        for dirpath, dirnames, filenames in os.walk(ROOT, followlinks=False):
            for fn in sorted(filenames):
                fp = Path(dirpath) / fn
                rel = fp.relative_to(ROOT)
                if rel.name in SKIP:
                    continue
                try:
                    f.write(f"{sha256(fp)}  {rel.as_posix()}\n")
                except OSError:
                    pass
    print(f"[OK] MANIFEST.md, SHA256SUMS ({total_files} files, {human(total)})")


if __name__ == "__main__":
    main()
