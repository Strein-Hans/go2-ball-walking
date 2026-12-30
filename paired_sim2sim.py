"""Paired Go2 MuJoCo evaluation. All simulations use validate_v2.Scene.run and actual ONNX inference."""
import argparse
import json
from pathlib import Path
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import mujoco as mj
import validate_v2 as val
from policy_io_v2 import Policy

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
