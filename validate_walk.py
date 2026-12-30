"""Evaluate closed-loop forward locomotion on the default MuJoCo ball.

No external pushes, no pose edits after reset. Passing a stand test does not imply
walking. See WALKING.md for the provisional criteria and their limitations.
"""
import argparse
import hashlib
import json
from pathlib import Path
import math
import numpy as np
import mujoco as mj
from paired_sim2sim import BatchScene
from policy_io_v2 import Policy
from validate_v2 import build_scene, LEGS, CONTROL_DT, SOURCE
from isaac.ball_contract_v2 import COMMAND_LIN_LIMIT

DT = CONTROL_DT


def strides(contact, gap, times):
    """Count complete swing intervals between two stable contacts at 50 Hz."""
    events = []
    for j in range(4):
        on = contact[:, j]
        changes = np.diff(on.astype(int))
        for end in np.where(changes == 1)[0] + 1:
            if end+2 >= len(on) or not on[end:end+3].all():
                continue
            start = end - 1
            while start > 0 and not on[start-1]:
                start -= 1
            if start < 3 or not on[start-3:start].all() or end-start < 3:
                continue
            height = float(gap[start:end, j].max())
            if height >= .005:
                events.append((int(end), j, height, end-start))
    events.sort()
    clusters = []
    for tick, j, height, steps in events:
        if not clusters or tick - clusters[-1][0] > 2:
            clusters.append((tick, {j}))
        else:
            clusters[-1][1].add(j)
    # A two-leg landing counts as one event. Ignore all-feet hops.
    alternating = 0
    prev = None
    for tick, group in clusters:
        if len(group) > 2:
            prev = None
            continue
        if prev is not None and tick-prev[0] <= 50 and group.isdisjoint(prev[1]):
            alternating += 1
        prev = tick, group
    return dict(landings_by_leg={leg:sum(e[1]==j for e in events) for j,leg in enumerate(LEGS)},
                alternating_transitions=alternating,
                landings=[dict(t=round(float(times[i]),3), leg=LEGS[j], gap_mm=round(1000*h,2),
                               swing_s=round(n*DT,3)) for i,j,h,n in events])


def analyze(trace, success, vx):
    """Assess commanded body-frame tracking together with world-frame travel."""
    t = trace["times"]
    assert t.size > 1 and np.allclose(np.diff(t), DT)
    b = trace["ball_xyz"][:, :2]
    base = trace["base_xyz"][:, :2]
    contact = trace["foot_contact"]
    gap = trace["foot_gap_m"]
    stats = strides(contact, gap, t)
    # Restrict falling trials to a diagnostic pre-fall interval. Never award
    # a pass to an early termination even if it travelled far in that interval.
    last = len(t)-1 if success else max(1,len(t)-1-25)
    start = min(50, last//3)
    span = (last-start)*DT
    displacement = b[last]-b[start]
    body_delta = base[last]-base[start]
    v = trace["ball_velocity_body"][start:last, 0]
    bins = np.arange(start,last+1,50)
    progress = float(np.mean(np.diff(b[bins,0]) >= vx*.5)) if len(bins) >= 2 else 0.
    by_leg = np.array(list(stats["landings_by_leg"].values()))
    offset = np.linalg.norm(base[:last+1]-b[:last+1],axis=1)
    mean_vx = float(v.mean())
    cross = float(abs(displacement[1]))
    criterion = dict(
        survived=bool(success),
        ball_tracks=bool(.6*vx <= mean_vx <= 1.4*vx and .6*vx <= displacement[0]/span <= 1.4*vx),
        body_follows=bool(.6*vx <= body_delta[0]/span <= 1.4*vx and offset.max() <= .20),
        sustained=bool(progress >= .6 and cross <= max(.10,.35*abs(displacement[0]))),
        steps=bool(by_leg.min()>=max(2,math.ceil(.35*span)) and
                   stats["alternating_transitions"] >= max(3,math.ceil(.75*span))))
    return dict(walk_pass=all(criterion.values()), checks=criterion,
                window_s=[round(float(t[start]),2),round(float(t[last]),2)],
                dx_ball_m=round(float(displacement[0]),5), dy_ball_m=round(float(displacement[1]),5),
                dx_base_m=round(float(body_delta[0]),5), mean_ball_vx_body=round(mean_vx,6),
                vx_rmse=round(float(np.sqrt(np.mean((v-vx)**2))),6),
                forward_fraction_1s=round(progress,4), max_base_ball_offset_m=round(float(offset.max()),5),
                max_gap_mm=(gap.max(axis=0)*1000).round(2).tolist(), **stats)


class FootScene(BatchScene):
    """Read actual MuJoCo contact constraints and ball-relative geom distance."""
    def sample(self):
        state = super().sample()
        if hasattr(self, "_samples"):
            touching = np.zeros(4, dtype=bool)
            for k in range(self.d.ncon):
                c = self.d.contact[k]
                if c.efc_address < 0:
                    continue
                a,b = int(c.geom1),int(c.geom2)
                if self.sphere not in (a,b):
                    continue
                other = b if a==self.sphere else a
                if other in self.foot:
                    touching[self.foot.index(other)] = True
            radial = self.d.geom_xpos[self.foot]-self.d.geom_xpos[self.sphere]
            gaps = np.linalg.norm(radial,axis=1)-self.radius-self.m.geom_size[self.foot,0]
            self._samples.append((touching,gaps))
        return state

    def test(self, policy, seed, seconds, vx, *, push_force=0.):
        self._samples = []
        row,trace = super().run(seconds, seed, .025, policy=policy, command=(vx,0.,0.),
                                push_force=push_force, push_time=5., push_duration=.12)
        # One initial query before capture, then one per saved control step.
        assert len(self._samples)==len(trace["times"])+1
        trace["foot_contact"],trace["foot_gap_m"] = map(np.asarray,zip(*self._samples[1:]))
        del self._samples
        assert np.array_equal(trace["foot_contact"].sum(axis=1),trace["feet_on_support"])
        return dict(**row,**analyze(trace,row["success"],vx)),trace


def evaluate(scene, folder, model, speed, seed, runs, duration):
    folder.mkdir(parents=True,exist_ok=False)
    build_scene(folder/"scene.xml",True,.50,1.50)
    policy=Policy(model)
    rows=[]
    for i in range(runs):
        row,trace=scene.test(policy,seed+i,duration,speed)
        rows.append(row)
        np.savez_compressed(folder/("trace.npz" if not i else f"trace-{seed+i}.npz"),**trace)
    result=dict(policy_sha256=policy.sha256,model=model.name,case="forward",vx=speed,
                controller="isaac_onnx_v2",mujoco=mj.__version__,horizon_s=duration,
                checked_samples=policy.checked_samples,max_sample_error=policy.max_sample_error,
                asset_commit=json.loads((SOURCE.parent/"SOURCE.json").read_text())["commit"],
                ball_radius_m=.5,ball_mass_kg=1.5,physics_dt_s=.002,control_dt_s=DT,
                initial_speed_bound_m_s=.025,foot_order=list(LEGS),n=runs,
                successes=sum(r["success"] for r in rows),walk_passes=sum(r["walk_pass"] for r in rows),
                mean_survival_s=round(float(np.mean([r["survival_s"] for r in rows])),4),
                mean_vx=round(float(np.mean([r["mean_ball_vx_body"] for r in rows])),6),
                trials=rows)
    (folder/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    (folder/"initial-state.json").write_text(json.dumps(scene.start_snapshot,indent=2),encoding="utf-8")
    print(folder,speed,"stand",result["successes"],"walk",result["walk_passes"],"of",runs,
          "mean_vx",result["mean_vx"], "avg_s",result["mean_survival_s"],
          "landings",[len(r["landings"]) for r in rows],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--vx",type=float,nargs="+",default=[.06,.08,.12])
    parser.add_argument("--seed",type=int,default=41000)
    parser.add_argument("--runs",type=int,default=3)
    parser.add_argument("--duration",type=float,default=15.)
    args=parser.parse_args()
    if args.runs<1 or args.duration<5 or args.seed<0 or abs(round(args.duration/DT)*DT-args.duration)>1e-8:
        parser.error("Use positive runs, non-negative seed, and duration >=5 at 20 ms resolution")
    if not all(.01<=v<=COMMAND_LIN_LIMIT for v in args.vx):
        parser.error("Use a positive forward command from .01 to .30")
    args.out.mkdir(exist_ok=False,parents=True)
    path=args.out/"scene.xml"
    build_scene(path,True,.5,1.5)
    scene=FootScene(path)
    for vx in args.vx:
        evaluate(scene,args.out/f"vx-{vx:.4f}",args.policy,vx,args.seed,args.runs,args.duration)


if __name__=="__main__":
    main()
