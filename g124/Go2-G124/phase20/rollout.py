"""Independent MuJoCo recomputation of a frozen Go2 policy, including foot geometry."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import argparse, hashlib, json, os, platform, sys, time

for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import mujoco as mj
import onnxruntime as ort
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'phase19'),str(ROOT),str(ROOT/'mj')]
from run_local import Agent,Recorder,digest,dump,JOINT_NAMES
from gait_audit import audit,load_model
from crosscheck import rescore

def check(model,checks):
    if not __debug__: raise RuntimeError('Python assertions must be enabled')
    for name,sha in {
        'scene.xml':'3970676693d8025e76044bf7dd106cffac78e2245d8291fcf21c478cfac47c37',
        'phase6_score.py':'2d08dab47a6ee0c3343db52b9436da742aeb68e917429f38617e41a8be8a5ee5',
        'phase7_eval_mj.py':'6933d8fc1a79788104b8c8bd73dd1641b0db34f0f2910ebf0bbdc5b3edd81172',
        'isaac/ball_contract_v2.py':'84c6eb8292927ffbbc7d6618555f4d24f402fb0de571bdaba60f1b5c3e2a3a73',
    }.items():
        assert digest(ROOT/'mj'/name)==sha,name
    actor,scene,_=objects(model)
    assert scene.joint_names==list(JOINT_NAMES) and scene.start_snapshot['foot_contact_count']==4
    assert scene.m.neq==0 and scene.m.nv==24
    np.testing.assert_allclose([scene.m.opt.timestep,scene.joint_damping,scene.joint_frictionloss,
        scene.m.geom_size[scene.sphere,0],scene.m.body_mass[scene.ball]],[.002,2.,.2,.5,1.5])
    for k in [scene.ball,scene.base]:
        assert scene.m.jnt_type[scene.m.body_jntadr[k]]==mj.mjtJoint.mjJNT_FREE
    samples=np.load(checks,allow_pickle=False)
    if isinstance(samples,np.lib.npyio.NpzFile):
        with samples as z:samples=z['samples']
    assert samples.shape[-1]==83 and samples.size and np.isfinite(samples).all()
    samples=samples.reshape(-1,83)
    y=np.stack([np.concatenate(actor.apply(r[:57],r[57:64])) for r in samples])
    err=np.abs(y-samples[:,64:])
    assert np.isfinite(err).all() and err.max()<1.e-4,(err[:,:12].max(),err[:,12:].max())
    return dict(sha256=digest(model),scene_sha256=digest(ROOT/'mj/scene.xml'),
        samples=len(samples),action_max=float(err[:,:12].max()),memory_max=float(err[:,12:].max()),
        numpy=np.__version__,mujoco=mj.__version__,onnxruntime=ort.__version__,python=platform.python_version(),
        platform=platform.system(),model=model.name)

@lru_cache(1)
def objects(model):
    return Agent(model),Recorder(ROOT/'mj/scene.xml'),load_model()

def trial(job):
    model,seed,out,save,force,onset=job
    actor,s,geom=objects(model)
    actor.clear()
    s._samples=[];s.forces=[]
    rec,tr=s.run(60,seed,.025,push_force=force,push_time=onset,push_duration=.12,policy=actor,command=(.04,0.,0.))
    tr['obs']=np.asarray(actor.obs);tr['actions']=np.asarray(actor.actions);tr['memory']=np.asarray(actor.states)
    tr['foot_contact'],gap=map(np.asarray,zip(*s._samples[1:]))
    tr['force_n']=np.asarray(s.forces[1:])
    tr['radial_m']=gap+s.radius+s.m.geom_size[s.foot,0]
    assert all(np.isfinite(v).all() for v in tr.values())
    assert len(tr['times'])==len(tr['actions'])+1==len(tr['memory'])
    np.testing.assert_allclose(tr['times'],np.arange(len(tr['times']))*.02,rtol=0,atol=1e-6)
    np.testing.assert_array_equal(tr['memory'][0],np.zeros(7))
    np.testing.assert_array_equal(tr['foot_contact'].sum(1),tr['feet_on_support'])
    ref=np.zeros(57)
    ref[5]=-1.;ref[54]=.08;ref[42:44]=np.random.default_rng(seed).uniform(-.025,.025,2)
    np.testing.assert_allclose(tr['obs'][0],ref,atol=1e-6,rtol=0)
    np.testing.assert_allclose(tr['obs'][:,54:57],np.broadcast_to([.08,0,0],tr['obs'][:,54:57].shape),rtol=0,atol=1e-6)
    np.testing.assert_allclose(tr['obs'][1:,30:42],tr['actions'][:-1].clip(-1,1),atol=1e-6,rtol=0)
    np.testing.assert_allclose(tr['obs'][:,42:45],tr['base_velocity_body'][:-1],atol=1e-6,rtol=0)
    np.testing.assert_allclose(tr['obs'][:,48:51],tr['ball_velocity_body'][:-1],atol=1e-6,rtol=0)
    assert abs(rec['push_applied_s']-(max(0,min(.12,rec['survival_s']-onset)) if force else 0))<1e-6
    a=rescore(tr,rec['success'])
    g=audit(tr,geom,expected_s=60)
    q=g['whole']
    a.update(seed=seed,init=tr['obs'][0,42:44].tolist(),force=force,onset=onset,push_duration=float(rec['push_applied_s']),
        tilt=float(tr['tilt_deg'].max()),dy=float(tr['ball_xyz'][-1,1]-tr['ball_xyz'][0,1]),
        geometry=g['pass'],geom_ex=q['exchanges'],geom_min_win=min(x['exchanges'] for x in g['segments']),
        ground_slip=q['ground_slip_ratio'],avg_foot_slip=q['stance_slip_mm_s'],gap_mm=q['median_gap_mm'],
        shift_mm=q['median_replant_mm'],max_gap_s=q['max_exchange_gap_s'],landings=q['landings_by_leg'],
        max_offset_mm=q['peak_offset_mm'],steps=10*len(tr['actions']),pose_sha256=hashlib.sha256(tr['qpos'].tobytes()).hexdigest())
    if save or not(a['strict'] and a['geometry']):
        np.savez_compressed(out/f's{seed}.npz',**tr)
        dump(out/f'audit_{seed}.json',g)
    dump(out/f'metrics_{seed}.json',a)
    return a

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--checks',type=Path,required=True)
    p.add_argument('--first',type=int,default=812000)
    p.add_argument('--count',type=int,default=1)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--save',type=int,default=1,help='Number of initial traces to keep, plus any failures')
    p.add_argument('--force',type=float,default=0)
    p.add_argument('--onset',type=float,default=5)
    p.add_argument('--out',type=Path,default=HERE/'runs'/str(time.time_ns()))
    args=p.parse_args()
    if min(args.count,args.workers)<1 or args.first<0 or args.force<0:p.error('Invalid range')
    out=args.out.resolve()
    model=args.model.resolve()
    verification=check(model,args.checks.resolve())
    print('Verified',verification,flush=True)
    out.mkdir(parents=True,exist_ok=False)
    dump(out/'verified.json',verification)
    t=time.monotonic()
    jobs=[(model,args.first+i,out,i<args.save,args.force,args.onset) for i in range(args.count)]
    rows=[]
    with ProcessPoolExecutor(max_workers=min(args.workers,args.count)) as workers:
        for i,r in enumerate(workers.map(trial,jobs)):
            rows.append(r)
            if i%8==0 or not r['strict'] or not r['geometry']:
                print(i+1,len(jobs),r['seed'],r['survival_s'],r['strict'],r['geometry'],r['exchanges'],
                      r['geom_ex'],round(r['full_dx'],3),round(r['dy'],3),round(time.monotonic()-t,1),flush=True)
    summary={k:sum(bool(r[k]) for r in rows) for k in ('success','minute','strict','geometry')}
    summary.update(n=len(rows),both=sum(bool(r['strict'] and r['geometry']) for r in rows),
                   first=args.first,sha256=verification['sha256'])
    dump(out/'summary.json',dict(summary=summary,trials=rows))
    print('PASS' if summary['both']==len(rows) else 'CHECK',summary,out,flush=True)
if __name__=='__main__':main()
