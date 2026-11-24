#!/usr/bin/env python3
"""Create the replay scene: T3 + airbrush + wall at x=1.45, floating base."""
import os

SRC = "/home/yang/桌面/scan-plan-spray/g1-wall-spray/models/tiangong3_airbrush_mjcf/tiangong3_airbrush_scene.xml"
MESH = "/home/yang/桌面/scan-plan-spray/g1-wall-spray/models/tiangong3_airbrush_mjcf/meshes/"
OUT = "/tmp/t3_retime_replay.xml"


def build(path=OUT):
    s = open(SRC, encoding="utf-8").read()
    s = s.replace('meshdir="meshes/"', f'meshdir="{MESH}"')
    # floating base: same free-joint name as the colleague's HDF5
    s = s.replace('<body name="pelvis" pos="0 0 1.01663">',
                  '<body name="pelvis" pos="0 0 1.01663">\n      <freejoint name="pelvis_to_world_joint"/>')
    # wall at x=1.45 (colleague's wall plane), slightly larger than the work rectangle
    s = s.replace('<geom name="floor" type="plane" size="12 12 0.05" pos="0 0 0" material="grid"\n          contype="0" conaffinity="0"/>',
                  '<geom name="floor" type="plane" size="12 12 0.05" pos="0 0 0" material="grid"\n          contype="0" conaffinity="0"/>\n'
                  '    <geom name="wall" type="box" pos="1.45 0 1.12" size="0.008 0.55 0.62"\n'
                  '          rgba="0.93 0.91 0.85 1" contype="0" conaffinity="0"/>')
    open(path, "w", encoding="utf-8").write(s)
    return path


if __name__ == "__main__":
    print(build())
