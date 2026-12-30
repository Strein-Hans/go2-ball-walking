"""Experimental joint-space reference combined with the frozen Isaac-trained ONNX.

The extra gait is designed in MuJoCo; results with it are NOT a zero-shot
Isaac-to-MuJoCo policy transfer. No modification of scene, pose or forces.
"""
from pathlib import Path
import numpy as np
from policy_io_v2 import Policy
from validate_v2 import build_scene
from validate_walk import FootScene
import json
import argparse

P2 = Path("results/phase2-train-20261229-160346/iter-0500")
P4 = Path("results/phase4-train-20261229-185509/iter-2250")
FIXED_04 = [3.613544762131435,0.3126800271135054,-0.13440501251896558,0.009459491943517492,-0.014877477187627289,0.07398953395304067,0.061164527074032166,0.0624884623531795,0.11249148835033661,-0.005111130720820982,-0.013910637077523094]


class ForwardAssist:
    commands = staticmethod(Policy.commands)
    def __init__(self, base, cfg, target_speed, seconds, heading_gain=0., lateral_sweep=0.):
        self.base = base
        self.i = 0
        self.offset = np.zeros((int(round(seconds*50))+2,12), dtype=np.float32)
        self.speed = target_speed
        self.heading_gain = heading_gain
        self.clipped_counts = np.zeros(12, dtype=int)
        self.angle = 0.
        self.steer = np.zeros(12)
        # Differential fore/aft foot references, per metre of correction.
        x_sign = np.array([1.,-1.,1.,-1.])
        knee = x_sign*np.array([.42,.42,-.42,-.42])/.167
        self.steer[1::3] = 4*(-x_sign/.264-.5*knee)
        self.steer[2::3] = 4*knee
        if target_speed == 0:
            return
        hz, duty, lag, reach, shift, fr, fl, rr, rl, yaw, spread = cfg
        t = np.arange(len(self.offset))[:,None]*.02
        ramp = np.clip((t-.8)/.8,0,1)
        p = ((t-.8)*hz + np.array([0.,.5,.5,0.]))%1.
        lift = np.where(p<duty,np.sin(np.pi*p/duty)**2,0.) * np.array([fr,fl,rr,rl])
        px = (p+lag)%1.
        swing = np.where(px<duty,np.cos(np.pi*px/duty),(px-duty)*2/(1.-duty)-1.)
        # Horizontal target motion follows the upper surface during stance.
        x = reach*swing + shift + yaw*np.array([1,-1,1,-1])
        z = lift - x*np.array([.42,.42,-.42,-.42])
        calf = -z / .167
        self.offset[:,1::3] = 4*ramp*(-x/.264-calf*.5)
        self.offset[:,2::3] = 4*ramp*calf
        self.offset[:,0::3] = 4*ramp*spread*np.array([-1,1,-1,1])
        # A small left/right stroke with opposite signs at the two axles.
        if lateral_sweep:
            self.offset[:,0::3] += 4*ramp*lateral_sweep/.264*swing*np.array([1.,1.,-1.,-1.])

    def predict(self,obs):
        # The ONNX sees the actual previous clipped command and the requested vx.
        y = self.base.predict(obs) + self.offset[self.i]
        if self.speed and self.heading_gain:
            # Estimate relative yaw by integrating the gyro and projected gravity.
            up = -obs[3:6].astype(np.float64)
            rate = 4.*np.dot(up[1:],obs[1:3]) / max(.3,1.-up[0]**2)
            self.angle += .02*rate
            y = y + self.steer*np.clip(self.angle*self.heading_gain,-.006,.006)*np.clip((self.i-40)/40.,0.,1.)
        self.clipped_counts += np.abs(y) > 1
        self.i += 1
        return y


def sample(scene,base,cfg,vx,seed,duration,heading_gain=0.,lateral_sweep=0.,push_force=0.):
    ctrl=ForwardAssist(base,cfg,vx,duration,heading_gain,lateral_sweep)
    row, trace = scene.test(ctrl,seed,duration,vx,push_force=push_force)
    row["clip_ratio_by_joint"] = (ctrl.clipped_counts/ctrl.i).round(5).tolist()
    row["clip_ratio"] = float(ctrl.clipped_counts.sum()/(12*ctrl.i))
    return row, trace


def score(row, vx):
    count=min(row["landings_by_leg"].values())
    if not row["success"]:
        return -10+row["survival_s"]*.1
    dx=row["dx_ball_m"]
    span=row["window_s"][1]-row["window_s"][0]
    target=span*vx
    return (3*min(dx/target,1.1) - 2*abs(dx-target)/target - 5*abs(row["dy_ball_m"])/target
            - 3*abs(row["dx_base_m"]-dx)/target + 2*min(1,count/span) + row['forward_fraction_1s']
            + min(1,row['alternating_transitions']/(span*2)) - .05*row["peak_tilt_deg"]
            - max(0,row["max_base_ball_offset_m"]-.05)*20 + int(row["walk_pass"]))


def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy",type=Path,default=P2)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--vx",type=float,default=.04)
    p.add_argument("--duration",type=float,default=7.)
    p.add_argument("--seed",type=int,default=52000)
    p.add_argument("--runs",type=int,default=1)
    p.add_argument("--cfg",type=str)
    p.add_argument("--search",type=int,default=0)
    p.add_argument("--rng",type=int,default=42)
    p.add_argument("--heading-gain",type=float,default=0.)
    p.add_argument("--lateral-sweep",type=float,default=0.,help="Front/rear opposing lateral stroke in metres")
    p.add_argument("--push-force",type=float,default=0.,help="Horizontal force (N) for 120 ms at 5 s; direction by seed")
    args=p.parse_args()
    if not 0 <= args.push_force < float("inf") or (args.push_force and (args.search or args.duration < 5.12)):
        p.error("Push tests require a fixed controller, finite nonnegative force and at least 5.12 s")
    args.out.mkdir(exist_ok=False,parents=True)
    path=args.out/"scene.xml"
    build_scene(path,True,.5,1.5)
    scene=FootScene(path)
    base=Policy(args.policy)
    if not 0 < args.vx <= .30 or args.runs < 1 or args.duration < 5 or abs(round(args.duration*50)-args.duration*50)>1e-8:
        p.error("Expected a positive speed <= .30, runs >=1 and duration >=5 at 20 ms resolution")
    cfg=([3.10,.40,-.05,.010,-.011,.078,.060,.065,.104,0,0] if args.search else FIXED_04)
    if args.cfg is not None:
        cfg=json.loads(args.cfg)
    if args.search:
        rng=np.random.default_rng(args.rng)
        sigma=np.array([.41,.054,.047,.005,.004,.018,.016,.018,.022,.003,.022])
        population=[]
        with (args.out/"search.jsonl").open("x") as f:
            for n in range(args.search):
                center=cfg if n<24 else population[rng.integers(min(7,len(population)))][1]
                vec=np.array(center) if n==0 else np.array(center)+sigma*rng.normal(size=len(sigma))*max(.3,1.-n/args.search)
                vec=np.clip(vec,[1.6,.27,-.18,.002,-.022,.03,.03,.03,.03,-.01,-.05],
                                [4.,.56,.14,.032,.006,.14,.14,.14,.14,.01,.05])
                row,_=sample(scene,base,vec,args.vx,args.seed,args.duration)
                value=score(row,args.vx)
                if not population or value>population[0][0]:
                    print(n,round(value,3),row['walk_pass'],row['dx_ball_m'],row['dy_ball_m'],row['landings_by_leg'],flush=True)
                population.append((value,vec.tolist()))
                population.sort(key=lambda t:t[0],reverse=True)
                f.write(json.dumps(dict(cfg=vec.tolist(),score=value,trial=row))+"\n")
                f.flush()
        return
    rows=[]
    for i in range(args.runs):
        row,trace=sample(scene,base,cfg,args.vx,args.seed+i,args.duration,args.heading_gain,args.lateral_sweep,args.push_force)
        np.savez_compressed(args.out/("trace.npz" if not i else f"trace-{i+args.seed}.npz"),**trace)
        rows.append(row)
        print(row["seed"],row["walk_pass"],row["survival_s"],row["dx_ball_m"],row["dx_base_m"],
              row["dy_ball_m"],row["landings_by_leg"],row["alternating_transitions"],row["checks"],flush=True)
    result=dict(controller="isaac_onnx_plus_mujoco_gait_reference",sha256=base.sha256,
                push=dict(force_n=args.push_force,time_s=5.,duration_s=.12) if args.push_force else None,
                command_vx=args.vx,horizon_s=args.duration,cfg=cfg,heading_gain=args.heading_gain,
                lateral_sweep_m=args.lateral_sweep,n=args.runs,trials=rows,
                successes=sum(t["success"] for t in rows),walk_passes=sum(t["walk_pass"] for t in rows))
    (args.out/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    (args.out/"initial-state.json").write_text(json.dumps(scene.start_snapshot,indent=2))


if __name__=="__main__":
    run()
