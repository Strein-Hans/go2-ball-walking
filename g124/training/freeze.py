"""Export one selected member without any dependence on its trial id or simulator."""
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np
import torch,onnx
from phase10_net import core
from actor20 import Gait,data
from phase9_model import make_actor
torch.set_num_threads(1)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('id',type=int)
    p.add_argument('out',type=Path)
    p.add_argument('--p5',type=Path,default=Path('../base'))
    args=p.parse_args()
    d=args.out
    weights=np.load(args.source,allow_pickle=False)
    assert weights.ndim==2 and 0<=args.id<len(weights)
    params=weights[args.id:args.id+1].astype('f')
    assert np.isfinite(params).all()
    base=core(args.p5)
    bank=data('cpu')
    actor=Gait(base,torch.from_numpy(params),bank).requires_grad_(False).eval()
    d.mkdir(exist_ok=False,parents=True)
    np.save(d/'params.npy',params,allow_pickle=False)
    np.savez_compressed(d/'state.npz',**{k:v.detach().cpu().numpy() for k,v in actor.state_dict().items()})
    fn=d/'walk.onnx'
    torch.onnx.export(actor,(torch.zeros(1,57),torch.zeros(1,7)),str(fn),
        input_names=['obs','memory'],output_names=['actions','next_memory'],opset_version=17)
    onnx.checker.check_model(str(fn))
    meta=dict(onnx=sha(fn),state=sha(d/'state.npz'),params=sha(d/'params.npy'),
       source=str(args.source),source_hash=sha(args.source),id=args.id,base=sha(args.p5/'policy.pt'),
       bank=sha(Path('../train.npz')),actor=sha(Path('actor20.py')),arch=sha(Path('phase9_model.py')),
       command=.04,dt=.02,physics_dt=.002)
    (d/'model.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta))
if __name__=="__main__":main()
