"""A robust joint training round. Use all three placements and an independent MuJoCo foot-geometry gate."""
from pathlib import Path
import numpy as np,json
e=Path("jointF.py").read_text()
def swap(a,b):
    global e
    assert e.count(a)==1,a
    e=e.replace(a,b)
swap('"cpu_eval.py"','"geosearch.py"')
swap('    cfg.scene.num_envs=n','''    cfg.scene.num_envs=n
    cfg.scene.env_spacing=args.spacing
    assert cfg.scene.filter_collisions and cfg.scene.replicate_physics''')
swap('    AppLauncher.add_app_launcher_args(p)','''    p.add_argument("--spacing",type=float,default=5.)
    AppLauncher.add_app_launcher_args(p)''')
swap('int(x["strict"]) for x in mu','int(x["strict"] and x["geometry"]) for x in mu')
swap('        rank=np.argsort(-reward)','''        mg=np.asarray([min(q['geom_min']/14.,1.)-.035*min(q['longest'],24) for q in mu]).reshape(args.mjreps,len(pop)).T
        drift=np.asarray([min(1,x['drift']) for x in rows]).reshape(len(pop),-1)
        reward+=.6*mg.mean(1)+.45*mg.min(1)-1.6*drift.max(1)-1.0*drift.mean(1)
        rank=np.argsort(-reward)''')
swap('            # Extra margin on direction, worst segment and forward speed.', '''            ix=[t for _,t in sc['exchange_ticks']]
            gap=np.diff([0,*ix,end]).max()*.02
            scoreval-=.035*min(20.,gap)
            # Extra margin on direction, worst segment and forward speed.''')
swap('wins=wins,drift=margin','wins=wins,drift=margin,gap=float(gap)')
a=e.index('                pop=evolve(')
b=e.index('        log("FINISHED"',a)
e=e[:a]+'''                # Local perturbations preserve the experienced gait. Sample new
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
'''+e[b:]
Path('jointG.py').write_text(e)
Path('jointG.sh').write_text(Path('jointF.sh').read_text().replace('jointF.py','jointG.py'))
p=np.load('geo_init.npy')
a=json.load(open('geoA.json'))
assert len(a)==len(p)*6
rank=[]
for i,g in enumerate(p):
    v=[r for r in a if r['idx']==i]
    ok=sum(r['geometry'] and r['strict'] for r in v)
    rank.append([float(np.mean([r["value"] for r in v])+min(r["value"] for r in v)+ok),i,ok,min(r["geom_min"] for r in v),round(max(r["longest"] for r in v),1)])
rank.sort(reverse=True)
Path('geoA_rank.json').write_text(json.dumps(rank))
print('GEOMETRY',sum(x[2]==6 for x in rank),rank[:8])
rng=np.random.default_rng(19561)
x=p[[a[1] for a in rank[:20]]+[0,1,2,10,16,18,3,5,7,6,4,8]].copy()
for i in range(23,len(x)):
    x[i]=x[i-23].copy()
    x[i,14]=rng.uniform(-.11,.1)
    x[i,11]=rng.uniform(-1.1,-.45)
    x[i,6]=rng.uniform(-.011,.002)
np.save('seedG.npy',x)
print('G READY',x.shape)
