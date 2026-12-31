"""Paired validation using fresh Isaac processes. Both arms are the first rollout after startup."""
from pathlib import Path
import numpy as np
from isaaclab.app import AppLauncher
import time,os,io,copy,argparse,traceback,json,hashlib
PULSES={"none":(0,0),"xp":(.05,0),"xm":(-.05,0),"yp":(0,.05),"ym":(0,-.05),"byp":(0,.03),"bym":(0,-.03)}

def main(args):
    import torch
    from actor20 import data, Gait, first_gen, evolve
    from phase10_net import core
    from isaac.ball_env_v5 import BallEnvV5Cfg,BallEnvV5,_in_body
    from phase6_score import score,_events,_walking
    device=args.device or "cuda:0"
    torch.backends.cuda.matmul.allow_tf32=False
    legs=["FR","FL","RR","RL"]
    args.out.mkdir(exist_ok=False)
    base=core(args.p5).to(device)
    bank=data(device)
    import onnx
    rng=np.random.default_rng(args.trainseed)
    pop=first_gen(args.candidates,rng) if args.load is None else np.load(args.load,allow_pickle=False).astype("f")[:args.candidates]
    assert len(pop)==args.candidates
    n=len(pop)*args.reps
    H=args.seconds*50
    fixed=[(args.first+j,0) for _ in pop for j in range(args.reps)]
    count=n
    cfg=BallEnvV5Cfg()
    cfg.scene.num_envs=n
    cfg.scene.env_spacing=args.spacing
    assert cfg.scene.filter_collisions and cfg.scene.replicate_physics
    cfg.sim.device=device
    cfg.seed=42
    cfg.initial_speed_bound=.025
    cfg.initial_height_offset=0.
    cfg.enable_dr=False
    cfg.command_resample_s=1.e6
    cfg.zero_command_prob=0.
    cfg.command_forward_min=cfg.command_forward_max=.04
    cfg.episode_length_s=args.seconds+3.
    push_tick=args.onset*50
    release=push_tick+6
    log_ticks={0,50,500,700}|{push_tick+k for k in (-26,-1,0,2,4,5,6,7,10,15,30,40,45,50,55,60,65,70,75,80,85,90,95,100,150)}
    init=torch.zeros(n,6,device=device)
    init[:count,:2]=torch.tensor(np.array([np.random.default_rng(s).uniform(-.025,.025,2) for s,f in fixed]),device=device)
    test_vec=torch.zeros(n,3,device=device)
    test_vec[:count,:2]=torch.tensor([[(1,0),(0,1),(-1,0),(0,-1)][s%4] for s,f in fixed],device=device)*torch.tensor([f for s,f in fixed],device=device)[:,None]
    period=torch.zeros(n,dtype=torch.long,device=device)
    onset=period.clone()
    force=torch.zeros_like(test_vec)
    prev=torch.zeros(n,12,device=device)
    frames=[]
    class Recovery(BallEnvV5):
        testing=False
        step_index=0
        def _reset_idx(self,ids):
            super()._reset_idx(ids)
            if ids is None:ids=torch.arange(n,device=device)
            if len(ids):
                if self.testing:self.robot.write_root_velocity_to_sim(init[ids].clone(),env_ids=ids)
                period[ids]=torch.randint(69,127,(len(ids),),device=device)
                onset[ids]=torch.randint(65,118,(len(ids),),device=device)
                self.commands[ids,0]=.04
                self.commands[ids,1:]=0.
        def _pre_physics_step(self,actions):
            super()._pre_physics_step(actions)
            if self.testing:
                self.live=False
                force.copy_(test_vec if self.live else torch.zeros_like(test_vec))
            else:
                self.live=True
                age=self.episode_length_buf-onset
                tick=age%period
                fresh=(age>=0)&(tick==0)
                angle=torch.rand(n,device=device)*(2.*np.pi)
                mag=8.+torch.rand(n,device=device)*11.
                pulse=torch.stack([mag*torch.cos(angle),mag*torch.sin(angle),torch.zeros_like(mag)],1)
                force.copy_(torch.where(fresh[:,None],pulse,force))
                force.mul_(((age>=0)&(tick<6))[:,None])
            if not self.live:
                self.robot.has_external_wrench=False
                self.robot._external_force_b.zero_()
        def _apply_action(self):
            super()._apply_action()
            if self.live:
                # The Isaac Lab 2.1 articulation writer applies local wrenches at each physics substep.
                self.robot.has_external_wrench=True
                local=_in_body(self.robot.data.root_quat_w,force)
                self.robot._external_force_b[:,self.base_body_idx]=local
                if self.testing:
                    self.dose+=.002*local[:count].norm(dim=1)
        def snapshot(self,failed):
            r,b=self.robot.data,self.ball.data
            p=r.root_pos_w[:count]-self.scene.env_origins[:count]
            s=b.root_pos_w[:count]-self.scene.env_origins[:count]
            rad=(r.body_pos_w[:count,self.foot_body_ids]-b.root_pos_w[:count,None,:]).norm(dim=-1)
            loads=self.contacts.data.net_forces_w[:count,self.foot_ids,:].norm(dim=-1)
            o=self._get_observations()["policy"][:count]
            frames.append(torch.cat((p,s,rad[:,order],loads[:,order],o,failed[:count,None].float()),dim=1).clone())
        def _get_dones(self):
            failed,timeout=super()._get_dones()
            if self.testing:self.snapshot(failed)
            return failed,timeout
        def _get_rewards(self):
            return torch.zeros(n,device=device)
    env=Recovery(cfg=cfg)
    order=[[f[:2].upper() for f in env.foot_names].index(leg) for leg in legs]
    assert env.step_dt==.02 and cfg.sim.dt==.002 and not env.dr and env.max_latency==0
    assert env.robot.data.body_names[env.base_body_idx]=="base"
    def reset(test):
        env.testing=test
        env.step_index=0
        force.zero_()
        env.robot.has_external_wrench=False
        env.robot._external_force_b.zero_()
        env.reset()
        env.sim.forward()
        # Force a new sensor timestamp after a same-time reset. No physics step.
        env.scene.update(dt=cfg.sim.dt)
        obs=env._get_observations()["policy"]
        if test:
            q=env.robot.root_physx_view.get_root_velocities()[:count]
            ref=torch.zeros_like(obs[:count])
            ref[:,42:45]=init[:count,:3]
            ref[:,5]=-1.
            ref[:,54]=.08
            log('RESET',float((obs[:count]-ref).abs().max()),float((q-init[:count]).abs().max()))
            torch.testing.assert_close(q,init[:count],atol=1.e-5,rtol=0.)
            torch.testing.assert_close(obs[:count],ref,atol=1.e-5,rtol=0.)
        return obs,torch.zeros((n,7),device=device)
    def log(tag,*args):
        print('P18_'+tag,*args,flush=True)
    def evaluate(pop,idx):
        import subprocess
        tic=time.monotonic()
        directory=args.out/f"gen{idx:02d}"
        directory.mkdir()
        np.save(directory/"pop.npy",pop,allow_pickle=False)
        first=args.first+idx*100
        assert args.reps%3==0 and args.mjreps==args.reps//3
        # slot[p,r] is a physical env id. Shuffle within each stratum.
        slot=np.stack([rng.permutation(len(pop))+s*len(pop) for s in range(args.reps)],axis=1)
        np.save(directory/"slot.npy",slot)
        np.save(directory/"origins.npy",env.scene.env_origins.cpu().numpy())
        take=torch.tensor(slot.reshape(-1),device=device)
        for k in range(args.reps):
            init[take[k::args.reps],:2]=torch.tensor(np.random.default_rng(first+k%args.mjreps).uniform(-.025,.025,2),device=device,dtype=init.dtype)
        cpu_log=(directory/"mj.log").open("w")
        proc=subprocess.Popen(["/root/autodl-tmp/go2_replica_L2P3AN46/env312/bin/python","-I","geosearch.py",str(directory/"pop.npy"),str(directory/"mu.json"),str(first),str(args.mjreps),str(args.seconds),"12"],stdout=cpu_log,stderr=subprocess.STDOUT)

        params=torch.tensor(pop,device=device).repeat_interleave(args.reps,dim=0)
        shuffled=torch.empty_like(params)
        shuffled[take]=params
        net=Gait(base,shuffled,bank).eval().requires_grad_(False)
        obs,mem=reset(True)
        frames.clear()
        env.snapshot(torch.zeros(n,dtype=torch.bool,device=device))
        checks=[]
        for j in range(H):
            act,nxt=net(obs,mem)
            if j%97==0:checks.append(torch.cat((obs,mem,act,nxt),1)[take[::args.reps]].clone())
            ob,_,failed,t,_=env.step(act)
            assert not t.any()
            mem=nxt*(~failed)[:,None]
            obs=ob["policy"]
            if j%500==0:log("ITER",idx,j,H,int(failed.sum()),round(time.monotonic()-tic,1))
        vals=torch.stack(frames).cpu().numpy()[:,slot.reshape(-1),:]
        assert vals.shape==(H+1,n,72) and np.isfinite(vals).all()
        rows=[]
        for k,(seed,f) in enumerate(fixed):
            failed=np.flatnonzero(vals[:,k,-1])
            end=int(failed[0]) if len(failed) else H
            z=vals[:end+1,k]
            o=z[:,14:71]
            tr=dict(times=np.arange(end+1)*.02,base_xyz=z[:,:3],ball_xyz=z[:,3:6],radial_m=z[:,6:10],force_n=z[:,10:14],
                    tilt_deg=np.degrees(np.arccos((-o[:,5]).clip(-1,1))),ball_velocity_body=o[:,48:51])
            ok=not len(failed)
            sc=score(tr,ok,.04)
            on=tr["force_n"]>1.
            on[0]=False
            _,original,_=_events(on,tr["radial_m"],False)
            walk=_walking(tr,ok,.04,original)
            stage=ok and sc["exchanges"]>=4*args.seconds/15 and sc["peak_tilt_deg"]<=20 and sc["max_no_support_s"]<.06 and sc["max_low_support_s"]<.1
            whole=bool(stage and walk["walk_pass"])
            wins=[]
            for a in range(0,end-749,750):
                seg=score({key:v[a:a+751] for key,v in tr.items()},a+750<end or ok,.04,continuing=a>0)
                wins.append([int(seg["walk_pass"] and seg["stage0_pass"]),seg["exchanges"]])
            strict=whole and len(wins)==args.seconds//15 and all(x[0] for x in wins)
            # A dense lexicographic surrogate with strong penalties for falling and missing any segment.
            frac=end/H
            dx=float(z[-1,3]-z[0,3]);dy=float(z[-1,4]-z[0,4])
            cnt=sc["exchanges"];rate=cnt/args.seconds
            scoreval=2.5*strict+1.3*whole+1.35*ok+1.1*frac+1.0*sum(x[0] for x in wins)/(args.seconds/15)
            scoreval+=.8*min(rate,1.5)+.45*min(1.,min([x[1] for x in wins],default=0)/10.)
            scoreval+=.4*sum(walk["walk_checks"].values())/5+.5*np.exp(-((dx/args.seconds-.04)/.012)**2)
            scoreval-=min(.7,abs(dy)/args.seconds*30.)+min(.5,sc["peak_tilt_deg"]*.015)
            ix=[t for _,t in sc['exchange_ticks']]
            gap=np.diff([0,*ix,end]).max()*.02
            scoreval-=.035*min(20.,gap)
            # Extra margin on direction, worst segment and forward speed.
            yd=np.diff(z[::750,4])
            xd=np.diff(z[::750,3])
            margin=float(np.max(np.abs(yd)/np.maximum(.25,xd))) if len(yd) else 1.
            narrow=min((x[1] for x in wins),default=0)
            scoreval+=.75*min(1.,narrow/12)-1.2*min(.9,margin)-.6*min(.9,abs(dy))
            rows.append(dict(seed=first+k%args.mjreps,slot=int(slot.ravel()[k]),block=k%args.reps//args.mjreps,idx=k//args.reps,time=end/50,ok=ok,dx=dx,dy=dy,body_dx=float(z[-1,0]-z[0,0]),
               tilt=sc["peak_tilt_deg"],ex=cnt,whole=whole,strict=bool(strict),wins=wins,drift=margin,gap=float(gap),value=float(scoreval),
               walk=walk["walk_checks"],support=sc["max_low_support_s"],init=o[0,42:44].tolist()))
        valscore=np.array([x["value"] for x in rows]).reshape(len(pop),args.reps)
        (directory/"metrics.json").write_text(json.dumps(rows,allow_nan=False))
        try:
            assert proc.wait(timeout=460)==0
        except subprocess.TimeoutExpired:
            proc.terminate()
            raise
        finally:cpu_log.close()
        mu=json.loads((directory/"mu.json").read_text())
        assert all(row["seed"]==first+i//len(pop) and row["idx"]==i%len(pop) for i,row in enumerate(mu))
        mj=np.array([x["value"] for x in mu]).reshape(args.mjreps,len(pop)).T
        ai=np.array([int(x["strict"]) for x in rows]).reshape(len(pop),args.reps)
        am=np.array([int(x["strict"] and x["geometry"]) for x in mu]).reshape(args.mjreps,len(pop)).T
        passed=ai.reshape(len(pop),3,-1).min(1)*am
        both=passed.sum(1)
        weakest=valscore.reshape(len(pop),3,-1).mean(2).min(1)
        reward=.5*valscore.mean(1)+.5*weakest+.30*np.quantile(valscore,.1,axis=1)+.28*mj.mean(1)+1.35*np.min(am,axis=1)+2.4*passed.mean(1)
        reward+=.22*valscore.min(1)+.4*(ai.min(1)==1)
        mg=np.asarray([min(q['geom_min']/14.,1.)-.035*min(q['longest'],24) for q in mu]).reshape(args.mjreps,len(pop)).T
        drift=np.asarray([min(1,x['drift']) for x in rows]).reshape(len(pop),-1)
        reward+=.6*mg.mean(1)+.45*mg.min(1)-1.6*drift.max(1)-1.0*drift.mean(1)
        rank=np.argsort(-reward)
        np.save(directory/"elite.npy",pop[rank],allow_pickle=False)
        (directory/"metrics.json").write_text(json.dumps(rows,allow_nan=False))
        def summary(k):
            g=rows[k*args.reps:(k+1)*args.reps]
            avg=lambda name:round(float(np.mean([x[name] for x in g])),3)
            return [int(k),round(float(reward[k]),3),sum(x["ok"] for x in g),sum(x["whole"] for x in g),sum(x["strict"] for x in g),avg("dx"),avg("dy"),avg("ex"),int(am[k].sum()),int(both[k])]
        info=[summary(k) for k in rank]
        log("RANK",idx,"first",summary(0),"best",info[:6],"n",len(pop),args.reps,round(time.monotonic()-tic,1))
        (directory/"ranking.json").write_text(json.dumps(info))
        np.savez_compressed(directory/"samples.npz",samples=torch.stack(checks).cpu().numpy())
        if idx==args.generations-1:
            for j,k in enumerate(rank[:min(5,len(pop))]):
                np.savez_compressed(directory/f"sample{j}.npz",frames=vals[:,k*args.reps])
        (directory/"done").write_text("ok")
        return rank
    try:
        log("BEGIN",args.candidates,args.reps,args.seconds,args.generations)
        with torch.no_grad():
            for idx in range(args.generations):
                rank=evaluate(pop,idx)
                # Local perturbations preserve the experienced gait. Sample new
                # heading feedback directions in the last quarter of the population.
                elite=pop[rank[:min(len(pop),7)]].copy()
                sigma=max(.21,args.sigma*.82**idx)
                widths=np.array([0,0,.011,.014,.007,.003,.0025,.06,.055,.055,.065,.105,.04,.025,.055,.014])
                for h in range(len(pop)):
                    if h<5:
                        pop[h]=elite[h%len(elite)]
                        continue
                    x=elite[rng.integers(len(elite))].copy()
                    if rng.random()<.35:
                        x[2:]=.7*x[2:]+.3*elite[rng.integers(len(elite)),2:]
                    x+=rng.standard_normal(len(x))*widths*sigma*rng.uniform(.25,1.35)
                    if h>=len(pop)*.75:
                        x[11]=rng.uniform(-1.12,-.42)
                        x[14]=rng.uniform(-.35,.08)
                        x[6]=rng.uniform(-.012,.002)
                    pop[h]=x
        log("FINISHED",args.generations)
    finally:
        env.close()
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--onset",type=int,choices=(4,5,6),default=5)
    p.add_argument("--p5",type=Path,required=True,help="frozen P2 directory")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--candidates",type=int,default=128)
    p.add_argument("--reps",type=int,default=8)
    p.add_argument("--seconds",type=int,default=15)
    p.add_argument("--generations",type=int,default=4)
    p.add_argument("--first",type=int,default=720000)
    p.add_argument("--load",type=Path)
    p.add_argument("--trainseed",type=int,default=202012)
    p.add_argument("--mjreps",type=int,default=2)
    p.add_argument("--sigma",type=float,default=.31)
    p.add_argument("--spacing",type=float,default=5.)
    AppLauncher.add_app_launcher_args(p)
    args=p.parse_args()
    launcher=AppLauncher(args)
    try:
        main(args)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        launcher.app.close()
