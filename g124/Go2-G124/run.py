"""Verify the delivery and simulate one or several full minutes offline in MuJoCo."""
from pathlib import Path
import sys,hashlib,argparse,json,time
ROOT=Path(__file__).resolve().parent
def verify():
    if not __debug__:raise RuntimeError('Use Python without -O')
    for line in (ROOT/'SHA256SUMS').read_text(encoding='utf8').splitlines():
        sha,rel=line.split('  ',1)
        p=ROOT/rel
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=sha:
            raise RuntimeError('File missing or modified: '+rel)
    print('Bundle files verified',flush=True)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=826000,help='First integer seed')
    p.add_argument('--count',type=int,default=1)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--save',type=int,default=1)
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    verify()
    sys.path.insert(0,str(ROOT/'phase20'))
    import rollout
    model=ROOT/'model'/'walk.onnx'
    checks=ROOT/'evidence'/'checks.npz'
    if args.verify:
        print(rollout.check(model,checks))
        return
    out=ROOT/'runs'/('s'+str(args.seed)+'-'+str(time.time_ns()))
    sys.argv=['rollout.py','--first',str(args.seed),'--count',str(args.count),'--workers',str(args.workers),
              '--save',str(args.save),'--model',str(model),'--checks',str(checks),'--out',str(out)]
    rollout.main()
    actual=json.loads((out/'summary.json').read_text(encoding='utf8'))
    rows=json.loads((ROOT/'evidence'/'mujoco-linux.json').read_text(encoding='utf8'))['trials']
    ref={r['seed']:r for r in rows}
    old=json.loads((ROOT/'evidence'/'split'/'metrics.json').read_text(encoding='utf8'))
    for r in actual['trials']:
        k=r['seed']
        if k in ref:
            same=all(r[f]==ref[k][f] for f in ('strict','geometry','exchanges','geom_ex','windows'))
            ia=[x for x in old if x['seed']==k]
            print('Seed',k,'matches reference walking checks:',same,'archived Isaac strict:',sum(x['strict'] for x in ia),'/',len(ia),
                  'ball travel difference (m):',round(r['full_dx']-ref[k]['full_dx'],8))
        else:print('No reference data for this seed. MuJoCo only.',k)
    if actual['summary']['both']!=args.count:raise SystemExit(2)
if __name__=='__main__':main()
