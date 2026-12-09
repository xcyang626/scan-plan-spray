#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""紧急全停喷涂机（关闭所有输出阀/泵，撤销控制权）。

不需要 token、不需要播放器在跑；机器人主机上直接执行：
    python3 spray_stop_all.py                # 只全停
    python3 spray_stop_all.py --deactivate    # 全停后停用 SDK 并释放 PLC

对应 SDK 服务 /sprayer_sdk/stop_all（Trigger），失败会打印原因并以 1 退出。
"""
import argparse
import json
import os
import sys

import rclpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sprayer_sdk_ctl import SprayerSDK


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deactivate", action="store_true",
                    help="全停后再停用 SDK 并释放 PLC")
    a = ap.parse_args()
    rclpy.init()
    node = rclpy.create_node("spray_stop_all")
    sdk = SprayerSDK(node)
    ok, msg = sdk.stop_all(timeout=8.0)
    print(json.dumps({"stop_all": ok, "message": msg}, ensure_ascii=False))
    rc = 0 if ok else 1
    if a.deactivate and ok:
        ok2, info = sdk.deactivate()
        print(json.dumps({"deactivate": ok2, "info": info}, ensure_ascii=False, default=str))
        rc = 0 if ok2 else 1
    try:
        node.destroy_node(); rclpy.shutdown()
    except Exception:
        pass
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
