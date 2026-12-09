#!/usr/bin/env python3
"""Convert one waist-yaw/roll/pitch + right-arm CSV to one 100% action."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np
import action_math

def load_height_column(path):
    """CSV 带 stand_height_target_m 时返回 (times, heights), 否则 None."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        if "stand_height_target_m" not in (r.fieldnames or []):
            return None
        ht, hv = [], []
        for row in r:
            ht.append(float(row["time_s"]))
            hv.append(float(row["stand_height_target_m"]))
    return np.asarray(ht, float), np.asarray(hv, float)


def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trajectory-csv",type=Path,required=True)
    p.add_argument("--arm-pose-json",type=Path,required=True)
    p.add_argument("--initial-stand-yaw",type=float,required=True)
    p.add_argument("--initial-stand-roll",type=float,required=True)
    p.add_argument("--initial-stand-pitch",type=float,required=True)
    p.add_argument("--source-waist-yaw-zero",type=float,default=0.0)
    p.add_argument("--source-waist-roll-zero",type=float,default=0.0)
    p.add_argument("--source-waist-pitch-zero",type=float,default=0.0)
    p.add_argument("--work-stand-height",type=float,default=0.98)
    p.add_argument("--output-dir",type=Path,default=Path("stand_waist3axis_live_100"))
    p.add_argument("--rate-hz",type=float,default=50.0)
    p.add_argument("--initial-hold-s",type=float,default=2.0)
    p.add_argument("--approach-s",type=float,default=25.0)
    p.add_argument("--task-speed-scale",type=float,default=1.0)
    p.add_argument("--task-ramp-s",type=float,default=3.0)
    p.add_argument("--end-hold-s",type=float,default=1.0)
    p.add_argument("--return-s",type=float,default=25.0)
    p.add_argument("--final-hold-s",type=float,default=2.0)
    p.add_argument("--max-total-duration-s",type=float,default=380.0)
    p.add_argument("--max-waist-speed",type=float,default=0.50)
    p.add_argument("--max-waist-acceleration",type=float,default=2.50)
    p.add_argument("--max-arm-speed",type=float,default=0.90)
    p.add_argument("--max-arm-acceleration",type=float,default=4.00)
    p.add_argument("--local-retime-transition-samples",type=int,default=12)
    p.add_argument("--local-retime-max-iterations",type=int,default=1000)
    p.add_argument("--pass-through",dest="pass_through",action="store_true",default=True,
                   help="默认: 不重定时/不叠加 approach/return, 任务 CSV 原样转成动作")
    p.add_argument("--legacy-approach",dest="pass_through",action="store_false",
                   help="恢复旧的 local_retime + approach/return")
    return p.parse_args()

def main():
    a=arguments()
    if not 0.85<=a.work_stand_height<=1.02: raise ValueError("standing height must be in [0.85,1.02] m")
    arm0=action_math.load_initial_arm(a.arm_pose_json)
    times,source=action_math.load_task(a.trajectory_csv)
    initial=[a.initial_stand_yaw,a.initial_stand_roll,a.initial_stand_pitch]
    zeros=[a.source_waist_yaw_zero,a.source_waist_roll_zero,a.source_waist_pitch_zero]
    rows=[[initial[k]+row[k]-zeros[k] for k in range(3)]+row[3:] for row in source]
    axis_limits=[(-2.20,2.20),(-0.65,0.65),(-0.65,0.65)]
    for i,row in enumerate(rows):
        for k,(value,bounds) in enumerate(zip(row[:3],axis_limits)):
            if not bounds[0]<=value<=bounds[1]:
                raise ValueError(f"mapped waist axis {k} outside {bounds} at row {i}: {value}")
    if a.pass_through:
        # 动作直通: 不做 local_retime, 不叠加 approach/return; 任务 CSV 已含首尾.
        a.task_only=True; a.task_speed_scale=1.0; a.task_ramp_s=0.0
        retime={"mode":"none","note":"pass-through; task CSV owns start/return and timing"}
        steps,stat,ratios=action_math.build_full_action(a,[*initial,*arm0],times,rows)
    else:
        times,retime=action_math.local_retime(times,rows,a.rate_hz,
            [a.max_waist_speed]*3+[a.max_arm_speed]*7,
            [a.max_waist_acceleration]*3+[a.max_arm_acceleration]*7,
            a.task_ramp_s,a.local_retime_transition_samples,a.local_retime_max_iterations)
        steps,stat,ratios=action_math.build_full_action(a,[*initial,*arm0],times,rows)
    if stat["duration_s"]>a.max_total_duration_s:
        raise RuntimeError(f"duration {stat['duration_s']:.2f}s exceeds {a.max_total_duration_s:.2f}s")
    height_col=load_height_column(a.trajectory_csv) if a.pass_through else None
    h_steps=None
    if height_col is not None:
        ht,hv=height_col
        step_times=np.asarray([float(s["time_s"]) for s in steps],float)
        h_steps=np.interp(step_times,ht,hv)
        print(f"height profile: per-step from CSV, {h_steps.min():.4f}~{h_steps.max():.4f} m")
    worst_name,worst=max(ratios.items(),key=lambda x:x[1])
    if worst>1.0+1e-6:
        if a.pass_through:
            print(f"WARNING pass-through: dynamic ratio {worst_name}={worst:.4f} >1; "
                  f"action kept unchanged (report only)")
        else:
            raise RuntimeError(f"expanded dynamic limit exceeded: {worst_name}={worst:.4f}")
    converted=[]
    for i,step in enumerate(steps):
        waist=step.pop("waist")
        h=float(h_steps[i]) if h_steps is not None else a.work_stand_height
        step["stand"]={"height":h,"roll":waist[1],"pitch":waist[2],"yaw":waist[0]}
        converted.append(step)
    common={"format":"tiangong_stand_waist3axis_right_arm_action_v3",
      "stage":"standing_100_percent","fraction":1.0,"rate_hz":a.rate_hz,
      "outputs":["/hric/robot/stand_cmd","/arm/cmd"],
      "forbidden_outputs":["/waist/cmd","/leg/cmd"],
      "right_arm_motor_ids":action_math.ARM_IDS,"waist_axes":["yaw","roll","pitch"],
      "work_stand_height":a.work_stand_height,
      "height_profile":("per-step from CSV" if h_steps is not None else "constant"),
      "stand_height_range_m":([float(h_steps.min()),float(h_steps.max())] if h_steps is not None
                              else [a.work_stand_height,a.work_stand_height]),
      "waist_mapping":"stand_axis=initial_stand_axis+(csv_axis-source_axis_zero)",
      "source_waist_zero_rad":zeros,
      "measured_initial":{"stand":converted[0]["stand"],"right_arm":arm0},
      "task_speed_scale":a.task_speed_scale,"metrics":stat,"limit_ratios":ratios,
      "expanded_generation_limits":{"waist_speed_rad_s":a.max_waist_speed,
       "waist_acceleration_rad_s2":a.max_waist_acceleration,"arm_speed_rad_s":a.max_arm_speed,
       "arm_acceleration_rad_s2":a.max_arm_acceleration,"stand_axis_ranges_rad":axis_limits},
      "local_hardware_retiming":retime}
    a.output_dir.mkdir(parents=True,exist_ok=True)
    action_path=a.output_dir/"stand_waist3axis_right_arm_100_percent.json"
    action_path.write_text(json.dumps({**common,"steps":converted},ensure_ascii=False,separators=(",",":"))+"\n",encoding="utf-8")
    manifest={k:v for k,v in common.items() if k!="measured_initial"}
    manifest.update({"hardware_ready":False,
      "hardware_ready_reason":"requires check-only preflight immediately before execution",
      "source_trajectory":str(a.trajectory_csv.resolve()),"action":action_path.name})
    (a.output_dir/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(manifest,ensure_ascii=False,indent=2))
    print(f"100% action: {action_path.resolve()}")

if __name__=="__main__": main()
