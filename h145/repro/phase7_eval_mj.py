import mujoco as mj
import numpy as np
import validate_v2 as val
from validate_v2 import CONTROL_DT

class BatchScene(val.Scene):
    """Same PD loop, vectorized only for this model's torque motors."""
    def __init__(self, path):
        super().__init__(path, True, .5)
        ids = np.array(self.acts)
        m = self.m
        assert np.all(m.actuator_biastype[ids] == mj.mjtBias.mjBIAS_NONE)
        assert np.all(m.actuator_ctrllimited[ids])
        self.gears = m.actuator_gear[ids, 0].copy()
        self.bounds = m.actuator_ctrlrange[ids].T.copy()
        self.ids = ids
        self.start_snapshot = self.initial_state()

    def position_hold(self):
        d = self.d
        u = (45*(self.targets - d.qpos[self.qids]) - 1.3*d.qvel[self.vids]) / self.gears
        d.ctrl[self.ids] = np.clip(u, *self.bounds)

class FootScene(BatchScene):
    """Read actual MuJoCo contact constraints and ball-relative geom distance."""
    def sample(self):
        state = super().sample()
        if hasattr(self, "_samples"):
            touching = np.zeros(4, dtype=bool)
            for k in range(self.d.ncon):
                c = self.d.contact[k]
                if c.efc_address < 0:
                    continue
                a,b = int(c.geom1),int(c.geom2)
                if self.sphere not in (a,b):
                    continue
                other = b if a==self.sphere else a
                if other in self.foot:
                    touching[self.foot.index(other)] = True
            radial = self.d.geom_xpos[self.foot]-self.d.geom_xpos[self.sphere]
            gaps = np.linalg.norm(radial,axis=1)-self.radius-self.m.geom_size[self.foot,0]
            self._samples.append((touching,gaps))
        return state

class Recorder(FootScene):
    def sample(self):
        row=super().sample()
        if hasattr(self,"forces"):
            f=np.zeros(4)
            buf=np.empty(6)
            for i in range(self.d.ncon):
                c=self.d.contact[i]
                if c.efc_address<0 or self.sphere not in (c.geom1,c.geom2):
                    continue
                foot=c.geom1 if c.geom2==self.sphere else c.geom2
                if foot not in self.foot:
                    continue
                mj.mj_contactForce(self.m,self.d,i,buf)
                f[self.foot.index(foot)]+=max(0.,buf[0])
            self.forces.append(f)
        return row
