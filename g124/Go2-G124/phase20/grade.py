"""Common independent 60 s, 4 x 15 s and transfer scoring for uncut trajectories."""
import numpy as np
import phase6_score as sc
FIELDS=('times','ball_xyz','base_xyz','force_n','radial_m','tilt_deg','ball_velocity_body')
def decode(z):
    if not np.isfinite(z).all() or z.ndim!=2 or z.shape[1]<72 or not 1<len(z)<=3001:
        raise ValueError('Invalid physical state samples')
    fail=np.flatnonzero(z[:,71])
    end=int(fail[0]) if fail.size else len(z)-1
    v=z[:end+1]
    o=v[:,14:71]
    return dict(times=np.arange(len(v))*.02,base_xyz=v[:,:3],ball_xyz=v[:,3:6],
        radial_m=v[:,6:10],force_n=v[:,10:14],tilt_deg=np.degrees(np.arccos((-o[:,5]).clip(-1,1))),
        ball_velocity_body=o[:,48:51]),not fail.size and end==3000

def grade(tr,ok):
    n=len(tr['times'])
    if n>3001 or n<2:raise ValueError('Bad horizon')
    ok=bool(ok and n==3001)
    st=sc.score(tr,ok,.04)
    on=tr['force_n']>1.
    on[0]=False
    _,original,_=sc._events(on,tr['radial_m'],False)
    walk=sc._walking(tr,ok,.04,original)
    flags=dict(tilt_ok=st['peak_tilt_deg']<=20.,no_hop=st['max_no_support_s']<.06,
        stable_support=st['max_low_support_s']<.1,sixteen_exchanges=st['exchanges']>=16)
    failures=[k for k,v in {**walk['walk_checks'],**flags}.items() if not v]
    segments=[]
    for j in range(0,n-750,750):
        part={k:tr[k][j:j+751] for k in FIELDS}
        w=sc.score(part,bool(j+750<n-1 or ok),.04,continuing=j>0)
        failed=[k for k,v in {**w['walk_checks'],**w['stage0_checks']}.items() if not v]
        segments.append(dict(start=j//50,ex=w['exchanges'],passed=bool(w['walk_pass'] and w['stage0_pass']),
            failed=failed,dx=w['dx_ball_m'],dy=w['dy_ball_m'],progress=w['forward_fraction_1s']))
    x,y=tr['ball_xyz'][-1,:2]-tr['ball_xyz'][0,:2]
    dx,dy=tr['base_xyz'][-1,:2]-tr['base_xyz'][0,:2]
    whole=ok and bool(walk['walk_pass'] and all(flags.values()))
    gaps=np.diff([0]+[int(k[1]) for k in st['exchange_ticks']]+[n-1]) if st['exchange_ticks'] and isinstance(st['exchange_ticks'][0],(list,tuple)) else np.diff([0]+list(st['exchange_ticks'])+[n-1])
    return dict(ok=ok,time=(n-1)/50.,whole=whole,strict=whole and len(segments)==4 and all(w['passed'] for w in segments),
        dx=float(x),dy=float(y),body_dx=float(dx),body_dy=float(dy),ex=st['exchanges'],tilt=st['peak_tilt_deg'],
        offset=walk['max_base_ball_offset_m'],progress=walk['forward_fraction_1s'],air=st['max_no_support_s'],
        weak=st['max_low_support_s'],max_gap=round(float(max(gaps))*.02,3),failures=failures,
        landings=walk['walk_landings_by_leg'],segments=segments,wins=[[int(w['passed']),w['ex']] for w in segments])
