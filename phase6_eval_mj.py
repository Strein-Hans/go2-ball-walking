"""Phase 6 fixed-command evaluation on the unchanged MuJoCo v5 scene, using ONNX on CPU."""
from pathlib import Path
import numpy as np
import mujoco as mj
import json
import argparse
import re
from policy_io_v2 import Policy
from validate_v2 import LEGS, build_scene, CONTROL_DT, SIM_DT
from isaac.ball_contract_v2 import JOINT_NAMES, HOME, BASE_Z, BALL_RADIUS
from validate_walk import FootScene, strides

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


class Tap:
    commands=staticmethod(Policy.commands)
    def __init__(self,p):
        self.p=p
        self.actions=[]
        self.obs=[]

    def predict(self,obs):
        self.obs.append(obs.copy())
        self.actions.append(self.p.predict(obs))
        return self.actions[-1]
