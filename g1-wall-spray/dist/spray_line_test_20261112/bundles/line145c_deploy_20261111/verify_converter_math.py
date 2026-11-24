#!/usr/bin/env python3
"""Offline bundle and trajectory contract checks; no ROS import required."""
from __future__ import annotations
import math
from pathlib import Path
import action_math

def main():
    assert action_math.smoothstep5(0.0)==0.0
    assert action_math.smoothstep5(1.0)==1.0
    assert action_math.ARM_IDS==list(range(21,28))
    times,rows=action_math.load_task(Path(__file__).with_name("joint_trajectory.csv"))
    assert len(times)==8267,(len(times),"unexpected row count")
    assert abs(times[-1]-275.533333333333)<1e-6
    assert all(len(row)==10 and all(math.isfinite(x) for x in row) for row in rows)
    expected=[(0,-0.344714282742831,1.46682864981945),
              (1,-0.297197765796568,0.436332312330066),
              (2,-0.314885209263738,0.115894722373761)]
    for index,low,high in expected:
        values=[row[index] for row in rows]
        assert abs(min(values)-low)<1e-9 and abs(max(values)-high)<1e-9
    sample_times=[0.0,0.04,0.11,0.18]
    sample_rows=[[0.0]*10,[0.1,-0.1,0.05,*([0.02]*7)],
                 [-0.05,0.08,-0.04,*([-0.01]*7)],[0.02]*10]
    samples=action_math.resample_task(sample_times,sample_rows,50.0,1.0,0.02)
    for k in range(10):
        low=min(row[k] for row in sample_rows)-1e-12; high=max(row[k] for row in sample_rows)+1e-12
        values=[action_math.q_of(step)[k] for step in samples]
        assert min(values)>=low and max(values)<=high,(k,min(values),max(values),low,high)
    print("waist yaw/roll/pitch CSV contract: PASS")
    print("shape-preserving 10-axis interpolation: PASS")
    print("right-arm motor IDs 21..27: PASS")

if __name__=="__main__": main()
