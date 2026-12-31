"""Replay a single frozen Go2 policy in Isaac Lab. All actions are recomputed."""
import argparse,hashlib,json,time,traceback,sys
from pathlib import Path
import numpy as np
from isaaclab.app import AppLauncher
from grade import grade,decode

HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main(args):
    import torch
    from actor20 import Gait
    from phase9_model import make_actor
    if (HERE/'isaac'/'ball_env_v5.py').exists():
        from isaac.ball_env_v5 import BallEnvV5Cfg,BallEnvV5,_in_body
    else:
        from ball_env_v5 import BallEnvV5Cfg,BallEnvV5,_in_body
    if not __debug__:raise ValueError('Run with assertions enabled')
    assert args.blocks>=1 and args.count>=1 and args.batches>=1 and args.spacing>=1.25
    folder=args.model.resolve()
    meta=json.loads((folder/'model.json').read_text())
    for k,p in [('onnx',folder/'walk.onnx'),('state',folder/'state.npz'),('params',folder/'params.npy'),
                ('actor',HERE/'actor20.py'),('arch',HERE/'phase9_model.py')]:
        assert sha(p)==meta[k],k
    args.out.mkdir(exist_ok=False,parents=True)
    device=args.device or "cuda:0"
    torch.backends.cuda.matmul.allow_tf32=False
    with np.load(folder/'state.npz',allow_pickle=False) as f:
        state={k:torch.from_numpy(f[k]) for k in f.files}
    np.testing.assert_array_equal(state['params'].numpy(),np.load(folder/'params.npy',allow_pickle=False))
    assert state['params'].shape[0]==1
    net=Gait(make_actor(),state['params'],state['bank'])
    net.load_state_dict(state,strict=True)
    net=net.to(device).eval().requires_grad_(False)
    n=args.blocks*args.count
    cfg=BallEnvV5Cfg()
    cfg.scene.num_envs=n
    cfg.scene.env_spacing=args.spacing
    cfg.sim.device=device
    cfg.seed=42
    cfg.initial_speed_bound=.025
    cfg.initial_height_offset=0.
    cfg.enable_dr=False
    cfg.command_resample_s=1.e6
    cfg.zero_command_prob=0.
    cfg.command_forward_min=cfg.command_forward_max=.04
    cfg.episode_length_s=63.
    assert cfg.scene.replicate_physics and cfg.scene.filter_collisions
    init=torch.zeros(n,6,device=device)
    force=torch.zeros(n,3,device=device)
    frames=[]
    poses=[]
    class Trial(BallEnvV5):
        recording=False
        tick=0
        def _reset_idx(self,ids):
            super()._reset_idx(ids)
            if ids is None:ids=torch.arange(n,device=device)
            if len(ids):
                self.robot.write_root_velocity_to_sim(init[ids].clone(),env_ids=ids)
                self.commands[ids,0]=.04
                self.commands[ids,1:]=0.
        def _pre_physics_step(self,actions):
            super()._pre_physics_step(actions)
            self.live=bool(args.force and args.onset*50<=self.tick<args.onset*50+6)
            if not self.live:
                self.robot.has_external_wrench=False
                self.robot._external_force_b.zero_()
        def _apply_action(self):
            super()._apply_action()
            if self.live:
                self.robot.has_external_wrench=True
                self.robot._external_force_b[:,self.base_body_idx]=_in_body(self.robot.data.root_quat_w,force)
                self.push_steps+=1
        def snapshot(self,failed):
            r,b=self.robot.data,self.ball.data
            p=r.root_pos_w-self.scene.env_origins
            s=b.root_pos_w-self.scene.env_origins
            feet=r.body_pos_w[:,self.foot_body_ids]
            rad=(feet-b.root_pos_w[:,None,:]).norm(dim=-1)
            loads=self.contacts.data.net_forces_w[:,self.foot_ids,:].norm(dim=-1)
            obs=self._get_observations()["policy"]
            frames.append(torch.cat((p,s,rad[:,order],loads[:,order],obs,failed[:,None].float()),dim=1))
            poses.append(torch.cat((r.root_quat_w,b.root_quat_w,(feet[:,order]-b.root_pos_w[:,None,:]).flatten(1)),1))
        def _get_dones(self):
            failed,timeout=super()._get_dones()
            if self.recording:self.snapshot(failed)
            return failed,timeout
        def _get_rewards(self):
            return torch.zeros(n,device=device)
    env=Trial(cfg=cfg)
    order=[[f[:2].upper() for f in env.foot_names].index(leg) for leg in ["FR","FL","RR","RL"]]
    assert env.step_dt==.02 and cfg.sim.dt==.002 and not env.dr and env.max_latency==0
    assert env.robot.data.body_names[env.base_body_idx]=="base"
    origins=env.scene.env_origins.cpu().numpy()
    np.save(args.out/'origins.npy',origins,allow_pickle=False)
    metadata=dict(model=meta['onnx'],state=meta['state'],first=args.first,count=args.count,blocks=args.blocks,
        batches=args.batches,spacing=args.spacing,force=args.force,onset=args.onset,device=device,
        dt=.02,physics_dt=.002,horizon=60,command=.04,torch=torch.__version__,numpy=np.__version__,
        runner=sha(Path(__file__)),scorer=sha(HERE/'phase6_score.py'),grade=sha(HERE/'grade.py'))
    (args.out/'config.json').write_text(json.dumps(metadata,indent=2))
    allrows=[]
    try:
        with torch.no_grad():
            for b in range(args.batches):
                start=time.monotonic()
                seeds=np.tile(np.arange(args.first+b*args.count,args.first+(b+1)*args.count),args.blocks)
                init[:,:2]=torch.tensor(np.array([np.random.default_rng(int(s)).uniform(-.025,.025,2) for s in seeds]),device=device)
                force[:,:2]=torch.tensor(np.array([(1,0),(0,1),(-1,0),(0,-1)])[seeds%4]*args.force,device=device)
                env.recording=False
                env.tick=0
                env.push_steps=0
                env.robot.has_external_wrench=False
                env.robot._external_force_b.zero_()
                env.reset()
                env.sim.forward()
                env.scene.update(dt=cfg.sim.dt)
                obs=env._get_observations()['policy']
                ref=torch.zeros_like(obs)
                ref[:,42:45]=init[:,:3]
                ref[:,5]=-1.
                ref[:,54]=.08
                torch.testing.assert_close(obs,ref,atol=1.e-5,rtol=0.)
                torch.testing.assert_close(env.robot.root_physx_view.get_root_velocities(),init,atol=1.e-5,rtol=0.)
                frames.clear()
                poses.clear()
                env.recording=True
                env.snapshot(torch.zeros(n,dtype=torch.bool,device=device))
                samples=[]
                h=torch.zeros((n,7),device=device)
                for j in range(3000):
                    env.tick=j
                    act,nxt=net(obs,h)
                    if j%97==0:samples.append(torch.cat((obs,h,act,nxt),1))
                    ob,_,failed,t,_=env.step(act)
                    assert not t.any()
                    h=nxt*(~failed)[:,None]
                    obs=ob['policy']
                    if j%500==0:print('STEP',b,j,round(time.monotonic()-start,2),flush=True)
                assert env.push_steps==(60 if args.force else 0)
                z=torch.stack(frames).cpu().numpy()
                pose=torch.stack(poses).cpu().numpy()
                assert z.shape==(3001,n,72) and pose.shape==(3001,n,20) and np.isfinite(pose).all()
                if args.raw:
                    np.save(args.out/f'raw{b:03d}.npy',z,allow_pickle=False)
                    np.save(args.out/f'pose{b:03d}.npy',pose,allow_pickle=False)
                np.savez_compressed(args.out/f'checks{b:03d}.npz',samples=torch.stack(samples).cpu().numpy())
                rows=[]
                for k,s in enumerate(seeds):
                    series=z[:,k]
                    tr,ok=decode(series)
                    m=grade(tr,ok)
                    ell=len(tr['times'])
                    assert np.max(np.abs(series[:ell,68:71]-[.08,0,0]))<1e-6
                    m.update(seed=int(s),block=k//args.count,slot=k,batch=b,origin=origins[k].tolist(),
                        init=series[0,56:58].tolist(),trajectory_hash=hashlib.sha256(series[:ell].tobytes()).hexdigest())
                    rows.append(m)
                    if k%args.count<args.save or not m['strict']:
                        np.savez_compressed(args.out/f's{s}_b{k//args.count}.npz',frames=series[:ell],poses=pose[:ell,k])
                allrows.extend(rows)
                (args.out/f'rows{b:03d}.json').write_text(json.dumps(rows,allow_nan=False))
                print('RESULT',b,n,*(sum(bool(r[key]) for r in rows) for key in ('ok','whole','strict')),
                      'seconds',round(time.monotonic()-start,2),flush=True)
        (args.out/'metrics.json').write_text(json.dumps(allrows,allow_nan=False))
        print('DONE',len(allrows),sum(r['strict'] for r in allrows),flush=True)
    finally:
        env.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--first',type=int,default=310000)
    p.add_argument('--count',type=int,default=24)
    p.add_argument('--blocks',type=int,default=3)
    p.add_argument('--batches',type=int,default=1)
    p.add_argument('--spacing',type=float,default=5.)
    p.add_argument('--force',type=float,default=0.)
    p.add_argument('--onset',type=int,choices=[4,5,6],default=5)
    p.add_argument('--save',type=int,default=1)
    p.add_argument('--raw',action='store_true')
    AppLauncher.add_app_launcher_args(p)
    args=p.parse_args()
    launcher=AppLauncher(args)
    try:main(args)
    except BaseException:
        traceback.print_exc()
        raise
    finally:launcher.app.close()
