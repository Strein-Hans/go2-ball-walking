"""Count each unique initial velocity once, retaining failures and all Isaac blocks."""
import argparse,csv,hashlib,json,math
from pathlib import Path
import numpy as np
def read(file):return json.loads(file.read_text(encoding='utf8'))
def stats(v):
    a=np.array(v,dtype=float)
    assert np.isfinite(a).all()
    return dict(mean=float(a.mean()),low=float(a.min()),high=float(a.max()),median=float(np.median(a)))
def interval(k,n):
    z=1.959963984540054
    p=k/n
    d=1+z*z/n
    mid=(p+.5*z*z/n)/d
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [max(0,mid-half),min(1,mid+half)]

def report(ai,mu,model,out,local=None):
    assert __debug__
    cfg=read(ai/'config.json')
    a=read(ai/'metrics.json')
    y=read(mu)
    b=y['trials']
    sha=hashlib.sha256(model.read_bytes()).hexdigest()
    assert sha==cfg['model']==y['summary']['sha256']
    assert cfg['dt']==.02 and cfg['physics_dt']==.002 and cfg['command']==.04 and cfg['horizon']==60
    keys=['ok','whole','strict']
    n=cfg['count']*cfg['batches']
    blocks=cfg['blocks']
    seeds=range(cfg['first'],cfg['first']+n)
    amap={(r['seed'],r['block']):r for r in a}
    bmap={r['seed']:r for r in b}
    assert len(amap)==len(a)==n*blocks and len(bmap)==len(b)==n
    rows=[]
    velocity_error=0.
    for s in seeds:
        v=bmap[s]
        assert v['force']==cfg['force'] and (not cfg['force'] or cfg['onset']==v['onset'])
        vel=np.random.default_rng(s).uniform(-.025,.025,2)
        group=[amap[s,k] for k in range(blocks)]
        for k,g in enumerate(group):
            assert g['slot']==k*cfg['count']+(s-cfg['first'])%cfg['count']
            assert g['batch']==(s-cfg['first'])//cfg['count']
            assert g['strict']==(g['whole'] and len(g['wins'])==4 and all(w[0] for w in g['wins']))
            if g['strict']:assert g['time']==60. and min(w[1] for w in g['wins'])>=4 and g['ex']>=16
        assert v['strict']==(v['minute'] and len(v['windows'])==4 and all(w[0] for w in v['windows']))
        if v['strict']:assert v['survival_s']==60. and v['steps']==30000 and min(w[1] for w in v['windows'])>=4 and v['exchanges']>=16
        diff=float(np.max(np.abs(np.array([x['init'] for x in group]+[v['init']])-vel)))
        assert diff<1e-6
        velocity_error=max(velocity_error,diff)
        row=dict(seed=s,vx=float(vel[0]),vy=float(vel[1]),mj_pass=int(v['strict']),mj_geometry=int(v['geometry']),
           mj_dx=v['full_dx'],mj_dy=v['dy'],mj_body_dx=v['full_body_dx'],mj_ex=v['exchanges'],mj_geo_ex=v['geom_ex'],
           mj_min_geo=v['geom_min_win'],mj_tilt=v['tilt'],mj_longest_gap=v['max_gap_s'])
        for k,g in enumerate(group):
            for label in ('slot','time','ok','whole','strict','ex','dx','dy','body_dx','tilt','max_gap'):
                row[f'isaac_{k}_{label}']=g[label]
            row[f'isaac_{k}_ex_15s']='/'.join(str(w[1]) for w in g['wins'])
            row[f'isaac_{k}_failed']='|'.join(g['failures']+[str(q['start'])+'s_'+key for q in g['segments'] for key in q['failed']])
        row.update(both_alive=int(all(g['ok'] for g in group) and v['success']),
           both_whole=int(all(g['whole'] for g in group) and v['minute']),
           both_strict=int(all(g['strict'] for g in group) and v['strict']))
        row['both_geometry']=int(row['both_strict'] and v['geometry'])
        rows.append(row)
    counts={key:sum(r[key] for r in rows) for key in ['both_alive','both_whole','both_strict','both_geometry','mj_pass','mj_geometry']}
    stats_a={k:stats([r[k] for r in a]) for k in ('dx','dy','body_dx','ex','time','tilt','max_gap','offset')}
    stats_b={k:stats([r[k] for r in b]) for k in ('full_dx','dy','full_body_dx','exchanges','geom_ex','geom_min_win','tilt','max_gap_s','gap_mm','shift_mm','ground_slip')}
    ai_by_group=[{key:sum(r[key] for r in a if r['block']==k) for key in keys} for k in range(blocks)]
    result=dict(sha256=sha,initial_velocity_max_error=velocity_error,n=n,blocks=blocks,first=seeds.start,last=seeds.stop-1,
        counts=counts,wilson95=interval(counts['both_geometry'],n),isaac_by_group=ai_by_group,
        isaac={key:sum(r[key] for r in a) for key in keys},isaac_stats=stats_a,mj_stats=stats_b,
        failed_seeds=[r['seed'] for r in rows if not r['both_geometry']])
    if local:
        t=read(local)
        assert t['summary']['sha256']==sha
        vals=t['trials']
        assert len(vals)==len({r['seed'] for r in vals}) and len(vals)>0
        assert all(x['force']==cfg['force'] and (not cfg['force'] or x['onset']==cfg['onset']) for x in vals)
        diff={key:sum(x[key]!=bmap[x['seed']][key] for x in vals) for key in ('strict','geometry','exchanges','geom_ex','windows','pose_sha256')}
        err={key:max(abs(x[key]-bmap[x['seed']][key]) for x in vals) for key in ('full_dx','full_body_dx','dy','tilt')}
        result['local']=dict(n=len(vals),diff=diff,max_abs_err=err,summary=t['summary'])
    out.mkdir(parents=True,exist_ok=False)
    (out/'summary.json').write_text(json.dumps(result,allow_nan=False,indent=2),encoding='utf8')
    with (out/'pairs.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(n,counts,ai_by_group,result.get('local'),flush=True)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for nm in ['ai','mu','model','out','local']:
        p.add_argument('--'+nm,type=Path,required=nm!='local')
    a=p.parse_args()
    report(a.ai,a.mu,a.model,a.out,a.local)
