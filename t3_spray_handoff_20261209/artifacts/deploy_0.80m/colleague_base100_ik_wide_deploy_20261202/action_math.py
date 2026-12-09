#!/usr/bin/env python3
"""Pure-Python math for waist-yaw/roll/pitch plus right-arm actions."""
from __future__ import annotations
import bisect, csv, json, math
from pathlib import Path

WAIST_NAMES = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
ARM_NAMES = ["shoulder_pitch_r_joint", "shoulder_roll_r_joint",
             "shoulder_yaw_r_joint", "elbow_pitch_r_joint",
             "elbow_yaw_r_joint", "wrist_pitch_r_joint", "wrist_roll_r_joint"]
ARM_IDS = [21, 22, 23, 24, 25, 26, 27]
WIDTH = 10

def load_initial_arm(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("arm") != "right" or data.get("sdk_motor_ids") != ARM_IDS:
        raise ValueError("arm pose must be a right-arm capture with IDs 21..27")
    q = [float(x) for x in data["joint_positions_rad"]]
    if len(q) != 7 or not all(math.isfinite(x) for x in q):
        raise ValueError("arm pose must contain seven finite positions")
    return q

def load_task(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        names = [*WAIST_NAMES, *ARM_NAMES]
        missing = [x for x in ["time_s", *names] if x not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"trajectory CSV missing columns: {missing}")
        times, rows = [], []
        for row in reader:
            times.append(float(row["time_s"]))
            rows.append([float(row[x]) for x in names])
    if len(times) < 2 or abs(times[0]) > 1e-6:
        raise ValueError("trajectory must start at t=0 and have at least two rows")
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("trajectory times must be strictly increasing")
    if not all(math.isfinite(x) for row in rows for x in row):
        raise ValueError("trajectory contains non-finite data")
    return times, rows

def smoothstep5(u):
    return 10*u**3 - 15*u**4 + 6*u**5

def make_step(q, phase):
    return {"phase": phase, "waist": q[:3], "right_arm": q[3:]}

def q_of(step):
    return [*step["waist"], *step["right_arm"]]

def interpolate(a, b, duration, rate, phase):
    count = max(2, int(round(duration*rate))+1)
    return [make_step([x+smoothstep5(i/(count-1))*(y-x) for x,y in zip(a,b)], phase)
            for i in range(count)]

def hold(q, duration, rate, phase):
    return [make_step(list(q), phase) for _ in range(max(1, int(round(duration*rate))))]

def ramp_integral(u):
    return 2.5*u**4 - 3*u**5 + u**6

def pchip_derivatives(times, rows):
    n, w = len(times), len(rows[0])
    if n == 2:
        d = [(rows[1][k]-rows[0][k])/(times[1]-times[0]) for k in range(w)]
        return [d[:], d[:]]
    h = [times[i+1]-times[i] for i in range(n-1)]
    delta = [[(rows[i+1][k]-rows[i][k])/h[i] for k in range(w)] for i in range(n-1)]
    out = [[0.0]*w for _ in range(n)]
    def endpoint(h0,h1,d0,d1):
        v=((2*h0+h1)*d0-h0*d1)/(h0+h1)
        if v*d0 <= 0: return 0.0
        if d0*d1 < 0 and abs(v)>3*abs(d0): return 3*d0
        return v
    for k in range(w):
        out[0][k]=endpoint(h[0],h[1],delta[0][k],delta[1][k])
        out[-1][k]=endpoint(h[-1],h[-2],delta[-1][k],delta[-2][k])
        for i in range(1,n-1):
            left,right=delta[i-1][k],delta[i][k]
            if left==0 or right==0 or left*right<=0: out[i][k]=0.0
            else:
                w1,w2=2*h[i]+h[i-1],h[i]+2*h[i-1]
                out[i][k]=(w1+w2)/(w1/left+w2/right)
    return out

def pchip_sample(times, rows, deriv, t, j):
    while j+1<len(times) and times[j+1]<t: j+=1
    if j+1>=len(times): return rows[-1][:],j
    h=times[j+1]-times[j]; u=min(1.0,max(0.0,(t-times[j])/h)); u2=u*u; u3=u2*u
    h00,h10,h01,h11=2*u3-3*u2+1,u3-2*u2+u,-2*u3+3*u2,u3-u2
    q=[h00*rows[j][k]+h10*h*deriv[j][k]+h01*rows[j+1][k]+h11*h*deriv[j+1][k]
       for k in range(WIDTH)]
    return q,j

def resample_task(times, rows, rate, speed_scale, requested_ramp, source_times=False):
    duration=times[-1]; ramp=min(max(0.0,requested_ramp),0.45*duration)
    real_duration=(duration+ramp)/speed_scale
    count=max(2,int(math.ceil(real_duration*rate))+1); deriv=pchip_derivatives(times,rows)
    result=[]; j=0
    for i in range(count):
        e=real_duration*i/(count-1)*speed_scale
        if ramp<=1e-12: t=min(duration,e)
        elif e<ramp: t=ramp*ramp_integral(e/ramp)
        elif e<=duration: t=0.5*ramp+e-ramp
        else:
            u=(e-duration)/ramp; t=duration-0.5*ramp+ramp*(u-ramp_integral(u))
        t=min(duration,max(0.0,t)); q,j=pchip_sample(times,rows,deriv,t,j)
        item=make_step(q,"task")
        if source_times: item["_source_time_s"]=t
        result.append(item)
    return result

def local_retime(times, rows, rate, speed_limits, accel_limits, ramp,
                 transition_samples=12, max_iterations=1000):
    dt_src=[b-a for a,b in zip(times,times[1:])]
    for iteration in range(max_iterations+1):
        work=[0.0]
        for dt in dt_src: work.append(work[-1]+dt)
        samples=resample_task(work,rows,rate,1.0,ramp,True); q=[q_of(s) for s in samples]
        dt=1.0/rate
        vel=[[(b[k]-a[k])/dt for k in range(WIDTH)] for a,b in zip(q,q[1:])]
        acc=[[(b[k]-a[k])/dt for k in range(WIDTH)] for a,b in zip(vel,vel[1:])]
        worst,kind,index=0.0,"speed",0
        for i,v in enumerate(vel):
            ratio=max(abs(x)/lim for x,lim in zip(v,speed_limits))
            if ratio>worst: worst,kind,index=ratio,"speed",i
        for i,v in enumerate(acc):
            ratio=max(abs(x)/lim for x,lim in zip(v,accel_limits))
            if ratio>worst: worst,kind,index=ratio,"acceleration",i+1
        info={"iterations":iteration,"source_duration_s":work[-1],
              "sampled_duration_s":(len(samples)-1)*dt,"worst_ratio":worst,"worst_kind":kind}
        if worst<=1.0+1e-6: return work,info
        if iteration==max_iterations: break
        t=samples[min(index,len(samples)-1)]["_source_time_s"]
        center=min(len(dt_src)-1,max(0,bisect.bisect_right(work,t)-1))
        factor=min(2.5,1.01*(worst if kind=="speed" else math.sqrt(worst)))
        radius=max(1,int(transition_samples)); lo=max(0,center-radius); hi=min(len(dt_src),center+radius+1)
        for i in range(lo,hi):
            distance=min(1.0,abs((i+0.5)-center)/radius)
            blend=0.5*(1+math.cos(math.pi*distance)); dt_src[i]*=1+(factor-1)*blend
    raise RuntimeError("local retiming did not converge: "+json.dumps(info))

def metrics(steps, rate):
    q=[q_of(s) for s in steps]; dt=1.0/rate
    vel=[[(b[k]-a[k])/dt for k in range(WIDTH)] for a,b in zip(q,q[1:])]
    acc=[[(b[k]-a[k])/dt for k in range(WIDTH)] for a,b in zip(vel,vel[1:])]
    return {"duration_s":(len(steps)-1)*dt,"step_count":len(steps),
            "max_speed_rad_s":[max((abs(v[k]) for v in vel),default=0) for k in range(WIDTH)],
            "max_acceleration_rad_s2":[max((abs(v[k]) for v in acc),default=0) for k in range(WIDTH)]}

def build_full_action(args, initial, times, rows):
    task=resample_task(times,rows,args.rate_hz,args.task_speed_scale,args.task_ramp_s)
    if getattr(args,"task_only",False):
        # 任务 CSV 自己已经含起步/回位; 不再叠加 approach/return/hold.
        steps=task
    else:
        end=q_of(task[-1]); steps=hold(initial,args.initial_hold_s,args.rate_hz,"initial_hold")
        steps+=interpolate(initial,rows[0],args.approach_s,args.rate_hz,"approach")[1:]
        steps+=task[1:]; steps+=hold(end,args.end_hold_s,args.rate_hz,"task_end_hold")
        steps+=interpolate(end,initial,args.return_s,args.rate_hz,"return")[1:]
        steps+=hold(initial,args.final_hold_s,args.rate_hz,"final_hold")
    dt=1.0/args.rate_hz
    for i,s in enumerate(steps): s.update(time_s=i*dt,duration=dt,spray_enable=False)
    stat=metrics(steps,args.rate_hz)
    ratios={"waist_speed":max(stat["max_speed_rad_s"][:3])/args.max_waist_speed,
            "waist_acceleration":max(stat["max_acceleration_rad_s2"][:3])/args.max_waist_acceleration,
            "arm_speed":max(stat["max_speed_rad_s"][3:])/args.max_arm_speed,
            "arm_acceleration":max(stat["max_acceleration_rad_s2"][3:])/args.max_arm_acceleration}
    return steps,stat,ratios
