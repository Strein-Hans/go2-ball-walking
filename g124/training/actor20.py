"""Train a gait residual on top of the original Isaac PPO balance network."""
import torch, numpy as np
from torch import nn
# period, end, amplitude, rear lift, stance, thigh, hip, roll, pitch, vx, vy, yaw, q, dq, lateral, swing extension
center=np.array([83,433,1.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.])
sd=np.array([0,0,.046,.06,.025,.012,.012,.22,.19,.18,.21,.20,.21,.14,.20,.075])
def first_gen(n,rng):
    pop=[]
    for p,e in [(83,433),(14,430),(14,431),(14,365),(14,299),(14,282),(14,349),(14,415),(14,501),(14,582),(14,667),(14,700),(14,703),(14,711),(14,715),(14,720)]:
        for mag in (1.,1.045,.975):
            a=center.copy()
            a[:3]=p,e,mag
            pop.append(a)
    while len(pop)<n:
        a=pop[rng.integers(len(pop))].copy() if len(pop)<50 else pop[rng.integers(48)].copy()
        a[2:]+=(rng.standard_normal(len(sd))*sd*rng.uniform(.35,1.3))[2:]
        pop.append(a)
    return np.array(pop[:n],np.float32)
def evolve(pop,rank,rng,scale):
    n=len(pop)
    elite=pop[rank[:max(8,n//8)]]
    new=list(elite[:min(8,n)])
    while len(new)<n:
        k=elite[rng.integers(len(elite))].copy()
        if rng.random()<.4:k[2:]=.55*k[2:]+.45*elite[rng.integers(len(elite)),2:]
        s=.65*sd+.35*elite.std(axis=0)
        s[:2]=0
        k+=rng.normal(size=len(k))*s*scale*rng.uniform(.25,1.15)
        k[2:]=np.clip(k[2:],center[2:]-3*sd[2:],center[2:]+3*sd[2:])
        new.append(k)
    return np.array(new,np.float32)
class Gait(nn.Module):
    def __init__(self,base,p,bank):
        super().__init__()
        self.base=base
        self.register_buffer('params',p)
        self.register_buffer('bank',bank)
        self.register_buffer('rear',p.new_tensor([[0.,0.,1.,1.]]))
        self.register_buffer('side',p.new_tensor([[1.,-1.,1.,-1.]]))
        self.register_buffer('front',p.new_tensor([[1.,1.,-1.,-1.]]))
    def forward(self,o,h):
        k=self.params
        b=self.base(o)
        # Internal gait phase. No external clock, environment label, push schedule or reset after a fall.
        phase=h[:,6].long()
        ref=self.bank[phase]
        t=h[:,6:7]+1.
        t=torch.where(t>=k[:,1:2],t-k[:,:1],t)
        yaw=h[:,0:1]-.08*(o[:,1:2]*o[:,4:5]+o[:,2:3]*o[:,5:6])/(1.-o[:,3:4].square()).clamp(min=.3)
        lat=(h[:,1:2]+.02*(o[:,42:43]*torch.sin(yaw)+o[:,43:44]*torch.cos(yaw))).clamp(-.3,.3)
        v=h[:,2:4]*.86+o[:,42:44]*.14
        state=torch.cat((yaw,lat,v,h[:,4:6],t),1)
        ref_o=ref[:,12:]
        ramp=((t-40.)*.02).clamp(0.,1.)
        y=ref[:,:12]
        lift=((-y[:,2::3]-.32)*1.35).clamp(0.,1.)
        ext=((-y[:,2::3]-.12)*3.).clamp(0,1)-lift
        flex=lift*k[:,3:4]*self.rear-(1.-lift)*k[:,4:5]+ext*k[:,15:16]
        flex=flex+(o[:,3:4]-ref_o[:,3:4])*k[:,8:9]*self.front+(o[:,4:5]-ref_o[:,4:5])*k[:,7:8]*self.side
        vx=(v[:,:1]-.5*o[:,54:55]).clamp(-.15,.15)
        vy=(v[:,1:2]-.5*o[:,55:56]).clamp(-.15,.15)
        hip=(k[:,6:7]+vy*k[:,10:11]+lat*k[:,14:15]).expand(-1,4)
        thigh=k[:,5:6]+k[:,9:10]*vx+k[:,11:12]*yaw.clamp(-.25,.25)*self.side
        add=torch.stack((hip,thigh+.5*flex,-flex),2).flatten(1)
        feedback=(ref_o[:,6:18]-o[:,6:18])*k[:,12:13]+(ref_o[:,18:30]-o[:,18:30])*k[:,13:14]
        gate=(o[:,54:55]>.0002).float()
        return b+gate*(y*k[:,2:3]+ramp*(add+feedback).clamp(-.24,.24)),state*gate
def data(device):
    with np.load('../train.npz',allow_pickle=False) as z:
        assert np.array_equal(z['seeds'],np.arange(57000,57010))
        return torch.tensor(np.concatenate([z['y'].reshape(10,750,12).mean(0),z['x'].reshape(10,750,57).mean(0)],1),device=device,dtype=torch.float32)
