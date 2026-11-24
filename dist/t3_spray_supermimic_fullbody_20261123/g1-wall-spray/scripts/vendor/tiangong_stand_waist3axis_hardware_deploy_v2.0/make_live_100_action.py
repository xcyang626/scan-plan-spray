#!/usr/bin/env python3
"""Capture live standing state and generate one 100% waist-3-axis action.

This generator reads feedback and writes files only. It publishes no command.
"""
from __future__ import annotations
import argparse, json, subprocess, sys, time
from pathlib import Path
import numpy as np
import rclpy
from geometry_msgs.msg import TwistStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from ros2_bridge_msgs.msg import ArmStatus, WaistStatus

ARM_IDS=list(range(21,28)); WAIST_IDS=[31,32,33]
ARM_NAMES=["shoulder_pitch_r_joint","shoulder_roll_r_joint","shoulder_yaw_r_joint",
           "elbow_pitch_r_joint","elbow_yaw_r_joint","wrist_pitch_r_joint","wrist_roll_r_joint"]

def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trajectory-csv",type=Path,default=Path("joint_trajectory.csv"))
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--samples",type=int,default=30)
    p.add_argument("--capture-timeout",type=float,default=20.0)
    p.add_argument("--max-joint-speed",type=float,default=0.08)
    p.add_argument("--max-joint-std",type=float,default=0.020)
    p.add_argument("--max-stand-std",type=float,default=0.020)
    p.add_argument("--stand-height",type=float,default=0.98)
    p.add_argument("--stand-height-tolerance",type=float,default=0.08)
    p.add_argument("--stand-attitude-agreement",type=float,default=0.15)
    p.add_argument("--approach-s",type=float,default=25.0)
    p.add_argument("--return-s",type=float,default=25.0)
    p.add_argument("--task-ramp-s",type=float,default=3.0)
    p.add_argument("--max-total-duration-s",type=float,default=380.0)
    p.add_argument("--max-waist-speed",type=float,default=0.50)
    p.add_argument("--max-waist-acceleration",type=float,default=2.50)
    p.add_argument("--max-arm-speed",type=float,default=0.90)
    p.add_argument("--max-arm-acceleration",type=float,default=4.00)
    return p.parse_args()

class Capture(Node):
    def __init__(self,max_speed):
        super().__init__("capture_standing_waist3axis_action_state")
        self.max_speed=max_speed; self.arm=[]; self.waist=[]; self.cmd=[]; self.stand=[]
        self.rejected_motion=0; self.rejected_error=0
        self.create_subscription(ArmStatus,"/data_logger/arm_status",self.arm_cb,qos_profile_sensor_data)
        self.create_subscription(WaistStatus,"/data_logger/waist_status",self.waist_cb,qos_profile_sensor_data)
        self.create_subscription(TwistStamped,"/hric/robot/stand_cmd_status",self.cmd_cb,qos_profile_sensor_data)
        self.create_subscription(TwistStamped,"/hric/robot/stand_status",self.stand_cb,qos_profile_sensor_data)
    @staticmethod
    def twist(msg): return [float(msg.twist.linear.z),float(msg.twist.angular.x),float(msg.twist.angular.y),float(msg.twist.angular.z)]
    def arm_cb(self,msg):
        state={int(x.name):x for x in msg.status}
        if not all(i in state for i in ARM_IDS): return
        if any(int(state[i].error)!=0 for i in ARM_IDS): self.rejected_error+=1; return
        if max(abs(float(state[i].speed)) for i in ARM_IDS)>self.max_speed: self.rejected_motion+=1; return
        self.arm.append([float(state[i].pos) for i in ARM_IDS])
    def waist_cb(self,msg):
        state={int(x.name):x for x in msg.status}
        if not all(i in state for i in WAIST_IDS): return
        if any(int(state[i].error)!=0 for i in WAIST_IDS): self.rejected_error+=1; return
        if max(abs(float(state[i].speed)) for i in WAIST_IDS)>self.max_speed: self.rejected_motion+=1; return
        self.waist.append([float(state[i].pos) for i in WAIST_IDS])
    def cmd_cb(self,msg): self.cmd.append(self.twist(msg))
    def stand_cb(self,msg): self.stand.append(self.twist(msg))

def stable(samples,count,max_std,label):
    if len(samples)<count: raise RuntimeError(f"captured only {len(samples)}/{count} {label} samples")
    values=np.asarray(samples[-count:],dtype=float)
    if not np.all(np.isfinite(values)): raise RuntimeError(f"non-finite {label} feedback")
    mean,std=np.mean(values,axis=0),np.std(values,axis=0)
    if float(np.max(std))>max_std: raise RuntimeError(f"unstable {label}: max std={np.max(std):.6f} > {max_std:.6f}")
    return mean,std

def main():
    a=arguments()
    if not a.trajectory_csv.is_file(): raise FileNotFoundError(a.trajectory_csv)
    if a.output_dir.exists(): raise FileExistsError(f"output exists: {a.output_dir}")
    rclpy.init(); node=Capture(a.max_joint_speed); deadline=time.monotonic()+a.capture_timeout
    try:
        while time.monotonic()<deadline:
            rclpy.spin_once(node,timeout_sec=0.1)
            if all(len(x)>=a.samples for x in (node.arm,node.waist,node.cmd,node.stand)): break
    finally:
        node.destroy_node(); rclpy.shutdown()
    arm,arm_std=stable(node.arm,a.samples,a.max_joint_std,"right-arm")
    waist,waist_std=stable(node.waist,a.samples,a.max_joint_std,"waist")
    cmd,cmd_std=stable(node.cmd,a.samples,a.max_stand_std,"stand-command-status")
    stand,stand_std=stable(node.stand,a.samples,a.max_stand_std,"stand-status")
    if abs(float(cmd[0])-a.stand_height)>a.stand_height_tolerance:
        raise RuntimeError(f"accepted height {cmd[0]:.4f} is not standing height {a.stand_height:.4f}")
    attitude=max(abs(float(stand[k])-float(cmd[k])) for k in range(1,4))
    if attitude>a.stand_attitude_agreement:
        raise RuntimeError(f"stand attitude does not track accepted command: max error={attitude:.4f}")
    a.output_dir.mkdir(parents=True)
    pose={"source_topic":"/data_logger/arm_status","arm":"right","sdk_motor_ids":ARM_IDS,
          "joint_names":ARM_NAMES,"joint_positions_rad":arm.tolist(),
          "standard_deviation_rad":arm_std.tolist(),"samples":a.samples}
    pose_path=a.output_dir/"right_arm_initial_pose_auto.json"
    pose_path.write_text(json.dumps(pose,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    live={"right_arm":pose,"waist_motor_ids":WAIST_IDS,"waist_motor_position_rad":waist.tolist(),
          "waist_motor_std_rad":waist_std.tolist(),"stand_cmd_status_mean":cmd.tolist(),
          "stand_cmd_status_std":cmd_std.tolist(),"stand_status_mean":stand.tolist(),
          "stand_status_std":stand_std.tolist(),"rejected_motion_samples":node.rejected_motion,
          "rejected_error_samples":node.rejected_error,"source_trajectory":str(a.trajectory_csv.resolve())}
    (a.output_dir/"live_initial_state.json").write_text(json.dumps(live,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    converter=Path(__file__).with_name("make_stand_arm_100_action.py")
    command=[sys.executable,str(converter),"--trajectory-csv",str(a.trajectory_csv),
      "--arm-pose-json",str(pose_path),"--initial-stand-roll",str(float(cmd[1])),
      "--initial-stand-pitch",str(float(cmd[2])),"--initial-stand-yaw",str(float(cmd[3])),
      "--work-stand-height",str(a.stand_height),"--output-dir",str(a.output_dir),
      "--approach-s",str(a.approach_s),"--return-s",str(a.return_s),
      "--task-ramp-s",str(a.task_ramp_s),"--max-total-duration-s",str(a.max_total_duration_s),
      "--max-waist-speed",str(a.max_waist_speed),"--max-waist-acceleration",str(a.max_waist_acceleration),
      "--max-arm-speed",str(a.max_arm_speed),"--max-arm-acceleration",str(a.max_arm_acceleration)]
    subprocess.run(command,check=True)
    print(json.dumps(live,ensure_ascii=False,indent=2))
    print("STANDING 100% WAIST-YAW/ROLL/PITCH ACTION CREATED")

if __name__=="__main__": main()
