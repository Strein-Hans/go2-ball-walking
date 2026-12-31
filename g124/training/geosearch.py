"""Evaluate a population in true independent MuJoCo rollouts with the same pose and command."""
from pathlib import Path
import sys,os,json,time,concurrent.futures as cf,functools
sys.path.insert(0,'../mjsearch')
import run as runner
import numpy as np
from phase6_score import score
sys.path.append(str(Path(__file__).resolve().parent))
from gait_audit_cloud import audit
class Network(runner.Actor):
    def __init__(self):
        opt=runner.ort.SessionOptions()
        opt.intra_op_num_threads=opt.inter_op_num_threads=1
        self.session=runner.ort.InferenceSession(Path('search20.onnx').read_bytes(),opt,providers=['CPUExecutionProvider'])
        self.reset()
    def forward(self,obs,state):
        a,h=self.session.run(None,{'obs':obs[None],'memory':state[None],'params':self.p})
        return a[0],h[0]
@functools.lru_cache(None)
def init():return Network(),runner.Recorder(runner.ENGINE/'scene.xml')
def job(inputs):
    k,params,s,H=inputs
    a,scene=init()
    a.p=params[None]
    r,t=runner.simulate(a,scene,s,seconds=H)
    windows=[]
    n=len(t['times'])
    for i in range(0,n-750,750):
        field={key:t[key][i:i+751] for key in ("times","base_xyz","ball_xyz","tilt_deg","force_n","radial_m","ball_velocity_body")}
        w=score(field,i+750<n-1 or r['success'],.04,continuing=i>0)
        windows.append([int(w['walk_pass'] and w['stage0_pass']),w['exchanges']])
    if H==60:
        r=runner.assess(r,t)
        whole=r['minute_pass']; ex=r['exchanges']
    else:
        whole=bool(len(windows) and all(x[0] for x in windows))
        ex=sum(x[1] for x in windows)
    dx,dy=(t['ball_xyz'][-1,:2]-t['ball_xyz'][0,:2]).tolist()
    minx=min((x[1] for x in windows),default=0)
    strict=bool(whole and len(windows)==H//15 and all(x[0] for x in windows))
    value=2.5*strict+1.3*whole+1.35*r['success']+1.1*r['survival_s']/H+sum(x[0] for x in windows)/(H/15)
    value+=.8*min(ex/H,1.5)+.45*min(1.,minx/10.)+.5*np.exp(-((dx/H-.04)/.012)**2)
    value-=min(.7,abs(dy)/H*30.)+min(.5,r['peak_tilt_deg']*.015)
    g=audit(t,scene.m,expected_s=H)
    q=g["whole"]
    fewest=min(w["exchanges"] for w in g["segments"])
    worst=q["max_exchange_gap_s"]
    value+=1.4*g["pass"]+.6*min(1.,fewest/12.)+.7*min(1.,q["exchanges"]/70.)-.04*min(worst,20.)
    return dict(idx=k,seed=s,geometry=g["pass"],geom_ex=q["exchanges"],geom_min=fewest,
                longest=worst,gap=q["median_gap_mm"],replant=q["median_replant_mm"],
                avg_slip=q["stance_slip_mm_s"],ground=q["ground_slip_ratio"],
                body_dx=float(t["base_xyz"][-1,0]-t["base_xyz"][0,0]),init=t['obs'][0,42:44].tolist(),ok=r['success'],time=r['survival_s'],whole=whole,strict=strict,ex=ex,wins=windows,dx=dx,dy=dy,tilt=r['peak_tilt_deg'],value=float(value))
def run(pop,out,first,num,H,workers=12):
    tick=time.monotonic()
    jobs=[(k,p,s,H) for s in range(first,first+num) for k,p in enumerate(pop)]
    with cf.ProcessPoolExecutor(workers) as ex:
        rows=[]
        for i,r in enumerate(ex.map(job,jobs)):
            rows.append(r)
            if i%24==0:print(i,len(jobs),round(time.monotonic()-tick,2),sum(x['strict'] for x in rows),flush=True)
    Path(out).write_text(json.dumps(rows,allow_nan=False))
    good=[k for k in range(len(pop)) if all(r['strict'] for r in rows if r['idx']==k)]
    print("MJ_FINISHED",len(rows),len(good),good[:24],round(time.monotonic()-tick,2),flush=True)
if __name__=='__main__':run(np.load(sys.argv[1]),sys.argv[2],*map(int,sys.argv[3:]))
