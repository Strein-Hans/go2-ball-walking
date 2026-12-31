"""Shared ONNX inference, free-ball physics and record I/O."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import argparse, hashlib, json, sys, time, platform
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
import mujoco as mj
import onnxruntime as ort

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'mj'))
from phase7_eval_mj import Recorder
from phase6_score import score
from isaac.ball_contract_v2 import JOINT_NAMES, ACTION_SCALE, HOME

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False,indent=2,
        default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist()),encoding='utf8')

class Agent:
    def __init__(self, file):
        options=ort.SessionOptions()
        options.intra_op_num_threads=options.inter_op_num_threads=1
        self.session=ort.InferenceSession(file.read_bytes(),options,providers=['CPUExecutionProvider'])
        self.inputs=self.session.get_inputs()
        assert [v.shape for v in self.inputs+self.session.get_outputs()]==[[1,57],[1,7],[1,12],[1,7]]
        self.clear()
    def clear(self):
        self.memory=np.zeros(7,np.float32)
        self.obs=[];self.actions=[];self.states=[self.memory]
    def apply(self,obs,state):
        a,s=self.session.run(None,{n.name:v[None] for n,v in zip(self.inputs,(obs,state))})
        return a[0],s[0]
    def predict(self,obs):
        a,self.memory=self.apply(obs,self.memory)
        self.obs.append(obs)
        self.states.append(self.memory)
        self.actions.append(a)
        return a
    @staticmethod
    def commands(action):
        return np.asarray(HOME)+ACTION_SCALE*action

