"""Stand, walk, stop and restart. Joint targets only. No resets between commands."""
from pathlib import Path
import argparse
import json
import numpy as np
from isaac.ball_contract_v2 import COMMAND_SCALE
from forward_residual import ForwardAssist, FIXED_04, P2, P4, Policy, build_scene, FootScene
from validate_walk import analyze, DT

# Seconds, desired ball velocity. This controller has two modes, not a continuous throttle.
PROGRAM = [(0.,0.), (5.,.04), (20.,0.), (30.,.04), (45.,0.)]
END = 60.


class Switch:
    commands = staticmethod(Policy.commands)
    def __init__(self, base, program, fade, brake=0., stance=None, blend=1., gain=0.):
        self.base = base
        self.stance = stance
        self.blend = blend
        self.walk = ForwardAssist(base,FIXED_04,.04,END)
        self.program = program
        self.fade = fade
        self.brake = brake
        self.stop_i = -500
        self.gain = gain
        self.smooth = np.zeros(2)
        self.accum = np.zeros(2)
        self.i = 0
        self.amp = 0.
        self.active = False
        self.history = []

    def predict(self,obs):
        speed = float(self.program[self.i])
        if speed and not self.active:
            self.walk.i = 40
        if self.active and not speed:
            self.stop_i = self.i
        self.active = bool(speed)
        self.amp = np.clip(self.amp+(.025 if speed else -DT/self.fade),0,1)
        # Replacing the command only. Preserve the same sensor readings, previous action,
        # joint target limits, PD gains and physics as validate_v2.
        obs = obs.copy()
        obs[-3] = speed * COMMAND_SCALE[0]
        if self.amp:
            # First ramp is already built into ForwardAssist. Add a fade on stop.
            y = self.walk.predict(obs)
            if not self.active:
                y -= (1.-self.amp)*self.walk.offset[self.walk.i-1]
        else:
            y = self.base.predict(obs)
        if self.stance is not None and not speed and self.stop_i >= 0:
            weight = self.blend*(1.-self.amp)
            y = (1-weight)*y + weight*self.stance.predict(obs)
        if not speed and self.brake and self.i-self.stop_i < 50:
            # One-second fore/aft reference pulse, tapered to avoid a hard switch.
            shift = self.brake*np.sin(np.pi*DT*(self.i-self.stop_i))**2
            knee = shift*np.array([.42,.42,-.42,-.42])/.167
            y[1::3] += 4*(-shift/.264-.5*knee)
            y[2::3] += 4*knee
        self.history.append(self.amp)
        self.i += 1
        # In the stop mode, compensate small residual drift. Estimate it from
        # the policy's existing body-frame velocity, not absolute world pose.
        self.smooth += .10*(obs[42:44]-self.smooth)
        if self.stop_i>0 and not self.active:
            self.accum += DT*self.smooth
        else:
            self.accum *= .95
        if self.stop_i>0 and self.gain:
            x,left=np.clip((1-self.amp)*self.gain*(self.smooth+.5*self.accum),-.015,.015)
            knee=x*np.array([.42,.42,-.42,-.42])/.167
            y[1::3]+=4*(-x/.264-.5*knee)
            y[2::3]+=4*knee
            y[0::3]+=4*left/.264
        return y


def rollout(scene, base, seed, folder, fade=.8, brake=0., stance=None, blend=1., gain=0., program=PROGRAM):
    cmd = np.zeros(int(END/DT))
    for start,v in program:
        cmd[int(round(start/DT)):] = v
    control = Switch(base,cmd,fade,brake,stance,blend,gain)
    scene._samples = []
    row,tr = scene.run(END,seed,.025,policy=control)
    tr['foot_contact'], tr['foot_gap_m'] = map(np.array,zip(*scene._samples[1:]))
    del scene._samples
    assert np.array_equal(tr['foot_contact'].sum(axis=1), tr['feet_on_support'])
    tr['requested_vx'] = np.r_[cmd[:control.i],cmd[control.i-1]]
    tr['assist_fade'] = np.r_[control.history,control.history[-1]]
    # Scene.run aggregates assume a constant command. Recompute per segment below.
    row.pop("ball_velocity_command_rmse_m_s")
    pieces=[]
    for (begin,v),(stop,_) in zip(program,program[1:]+[(END,0.)]):
        lo = round(begin/DT)
        hi = round(stop/DT)
        if hi>=len(tr['times']):
            break
        seg={k:x[lo:hi+1] for k,x in tr.items()}
        part=dict(start=begin,stop=stop,command=v)
        a,b = seg['ball_xyz'],seg['base_xyz']
        part.update(dx_m=float(a[-1,0]-a[0,0]),dy_m=float(a[-1,1]-a[0,1]),
                    dx_base_m=float(b[-1,0]-b[0,0]))
        if v:
            metrics=analyze(seg,True,v)
            part.update(steps=metrics['landings_by_leg'],passed=metrics['walk_pass'],
                        checks=metrics['checks'],mean_vx=metrics['mean_ball_vx_body'])
        else:
            later=a[100:,:2]
            part["settled_max_travel_m"]=float(np.linalg.norm(later-later[0],axis=1).max())
            part["settled_four_foot_fraction"]=float(seg['foot_contact'][100:].all(axis=1).mean())
            part["passed"]=part["settled_max_travel_m"]<=.05 and part["settled_four_foot_fraction"]>=.95
        pieces.append(part)
    row["pieces"]=pieces
    row["program"]=program
    row["passed"]=row['success'] and len(pieces)==len(program) and all(seg['passed'] for seg in pieces)
    np.savez_compressed(folder/("trace.npz" if not (folder/"trace.npz").exists() else f"trace-{seed}.npz"),**tr)
    return row


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=54000)
    parser.add_argument("--runs",type=int,default=5)
    parser.add_argument("--fade",type=float,default=.4)
    parser.add_argument("--gain",type=float,default=.08)
    parser.add_argument("--brake",type=float,default=0.)
    parser.add_argument("--stance-blend",type=float,default=0.)
    parser.add_argument("--vary-timing",action="store_true",help="Perturb all four transitions independently by up to 2 s.")
    args=parser.parse_args()
    if not 0<=args.stance_blend<=1 or not 0<args.fade<10 or args.runs<1:
        parser.error("Choose a stance blend in [0,1], a fade in (0,10) and positive runs")
    args.out.mkdir(exist_ok=False,parents=True)
    path=args.out/"scene.xml"
    build_scene(path,True,.5,1.5)
    scene=FootScene(path)
    base=Policy(P2)
    stance=Policy(P4) if args.stance_blend else None
    rows=[]
    for seed in range(args.seed,args.seed+args.runs):
        program=PROGRAM
        if args.vary_timing:
            rng=np.random.default_rng(seed+1000000)
            program=[PROGRAM[0]]+[(round(t+int(rng.integers(-100,101))*DT,2),v) for t,v in PROGRAM[1:]]
        row=rollout(scene,base,seed,args.out,args.fade,args.brake,stance,args.stance_blend,args.gain,program)
        rows.append(row)
        print(seed,row["survival_s"],row["passed"],[(round(t['dx_m'],3),t['passed']) for t in row["pieces"]],flush=True)
    d=dict(controller="isaac_onnx_plus_mujoco_switched_gait",policy_sha256=base.sha256,
           n=args.runs,horizon_s=END,program=None if args.vary_timing else PROGRAM,stop_fade_s=args.fade,brake_m=args.brake,successes=sum(t["success"] for t in rows),
           stance_blend=args.stance_blend,stance_sha256=stance.sha256 if stance else None,drift_gain=args.gain,
           switch_passes=sum(t["passed"] for t in rows),trials=rows)
    (args.out/"results.json").write_text(json.dumps(d,indent=2))
    (args.out/"initial-state.json").write_text(json.dumps(scene.start_snapshot,indent=2))
