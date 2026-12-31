"""State-feedback imitation on an RL balance backbone. No phase or step input."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
import hashlib, json
from phase9_model import make_actor

SHA="532b055cfd337e1fdb5f89d46ac177dad125c0e43994d90d29caa5123b6b8a0b"

def core(folder):
    assert hashlib.sha256((folder/'policy.pt').read_bytes()).hexdigest()==SHA
    a=make_actor()
    s=torch.load(folder/'policy.pt',map_location="cpu",weights_only=True)
    a.load_state_dict({k[6:]:v for k,v in s["model_state_dict"].items() if k.startswith("actor.")})
    return a.eval().requires_grad_(False)


def features(x,b,m):
    q,v,p=x[:,6:18],x[:,18:30],x[:,30:42]
    e=p-b
    return {0:x[:,:54],1:x[:,6:42],2:torch.cat((e,v,q),1),3:torch.cat((e,v),1),
            4:e,5:x[:,18:42],6:torch.cat((e,x[:,:54]),1),7:x[:,6:30],
            8:torch.cat((p,q),1),9:torch.cat((e,q),1),10:torch.cat((e,v*.5,q*2),1),
            11:torch.cat((x[:,:54]*.35,e),1)}[m]


class Matching(nn.Module):
    def __init__(self,x,b,y,mode,k,norm):
        super().__init__()
        f=features(x,b,mode)
        scale=f.std(0,correction=0).clamp(min=.001)**(-norm)
        self.mode,self.k=mode,k
        bank=f*scale
        self.register_buffer("scale",scale)
        self.register_buffer("dictionary",bank.t().contiguous())
        self.register_buffer("bias",.5*bank.square().sum(-1))
        self.register_buffer("targets",y)

    def forward(self,x,b):
        cost=self.bias-(features(x,b,self.mode)*self.scale)@self.dictionary
        if self.k==1:
            return self.targets[torch.argmin(cost,1)]
        return self.targets[cost.topk(self.k,largest=False).indices].mean(1)


class Student(nn.Module):
    def __init__(self,m):
        super().__init__()
        self.mode=m
        self.net=nn.Sequential(nn.Linear({1:36,2:36,4:12,10:36,11:66}[m],96),nn.SiLU(),
                   nn.Linear(96,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,12))
    def forward(self,x,b):
        return self.net(features(x,b,self.mode))


class Full(nn.Module):
    def __init__(self,actor,student,gain=1.):
        super().__init__()
        self.base=actor
        self.student=student
        self.gain=gain
    def forward(self,x):
        b=self.base(x)
        return b+(x[:,54:55]>2.e-4).float()*self.student(x,b)*self.gain


def data(path):
    with np.load(path) as a:
        assert tuple(a["seeds"])==tuple(range(57000,57010))
        order=np.random.default_rng(42).permutation(len(a["x"]))
        return tuple(torch.tensor(a[k][order],device="cuda") for k in ("x","b","y"))


def fit(x,b,y,mode,sd,steps=2200):
    net=Student(mode).cuda()
    f=features(x,b,mode)
    optim=torch.optim.AdamW(net.parameters(),lr=.004)
    for i in range(steps):
        if i in (steps*7//10,steps*9//10):
            optim.param_groups[0]['lr']*=.2
        ids=torch.randint(len(y),(1024,),device="cuda")
        pred=net.net(f[ids]+torch.randn_like(f[ids])*sd)
        loss=(pred-y[ids]).square().mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
    net=net.eval().requires_grad_(False)
    print("G10_FIT",mode,sd,float((net(x,b)-y).square().mean().sqrt()),flush=True)
    return net


def export(path,actor,student,gain=1.):
    import onnx,copy
    net=copy.deepcopy(Full(actor,student,gain)).cpu().eval()
    torch.onnx.export(net,torch.zeros(1,57),str(path),input_names=["obs"],output_names=["actions"],opset_version=17)
    onnx.checker.check_model(str(path))
    print("G10_EXPORT",path,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
