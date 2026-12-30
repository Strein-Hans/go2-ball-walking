"""Fit a state-feedback residual to archived MuJoCo demonstrations.

The deployed predictor is memoryless. It uses only one 57-value observation
(including previous clipped action) and the frozen P2 actor on that observation.
"""
import os
for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_key] = "1"
from pathlib import Path
import argparse
import json
import hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco as mj
from phase6_eval_mj import Recorder, Tap
from phase6_score import score
from policy_io_v2 import Policy

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results/phase7-reward-design/assisted"
P2 = ROOT / "results/phase2-train-20261229-160346/iter-0500"
SCENE = ROOT / "results/walk-v1-20261230/straight-final/scene.xml"
TRAIN = tuple(range(57000,57010))


def collect(seed):
    """Teacher-forced replay for observation recovery only, never used in evaluation."""
    meta = json.loads((DATA/"meta.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == meta["scene_sha256"]
    base = Policy(P2)
    assert meta["sha256"] == base.sha256 and meta["command_vx"] == .04
    with np.load(DATA/f"{seed}.npz",allow_pickle=False) as t:
        labels = t["actions"]
        class Recorded:
            i = 0
            def predict(self,obs):
                self.i += 1
                return labels[self.i - 1]
        scene, tap = Recorder(SCENE), Tap(Recorded())
        r, tr = scene.test(tap,seed,15.,.04)
        assert r["success"] and len(tap.obs)==750
        np.testing.assert_array_equal(t["qpos"],tr["qpos"])
        obs = np.array(tap.obs)
        prior = np.stack([base.predict(o) for o in obs])
        return obs, prior, labels-prior


def trial(policy, seed, folder=None, seconds=15., cmd=.04, push=0.):
    scene = Recorder(SCENE)
    tap = Tap(policy)
    scene.forces = []
    row,tr = scene.test(tap, seed, seconds, cmd, push_force=push)
    tr["force_n"] = np.asarray(scene.forces[1:])
    tr["radial_m"] = tr["foot_gap_m"] + .5 + scene.m.geom_size[scene.foot,0]
    tr["obs"], tr["actions"] = np.array(tap.obs),np.array(tap.actions)
    np.testing.assert_array_equal(tr["obs"][1:,30:42],tr["actions"][:-1].clip(-1.,1.))
    ev = score(tr,row["success"],cmd)
    if folder is not None:
        np.savez_compressed(folder/f"{seed}.npz",**tr)
    return dict(seed=seed, seconds=row["survival_s"], reason=row["reason"],
                cmd=cmd,push=push,push_applied_s=row["push_applied_s"],
                success=row["success"], walk_pass=row["walk_pass"], checks=row["checks"],
                dx=row["dx_ball_m"],dy=row["dy_ball_m"],dv=row["dx_base_m"],
                tilt=row["peak_tilt_deg"], alt=row["alternating_transitions"],
                by_leg=row["landings_by_leg"],landing=ev["landings"],ex=ev["exchanges"],
                walk6=ev["walk_pass"],pass6=ev["stage0_pass"],
                dx_total=float(tr["ball_xyz"][-1,0]-tr["ball_xyz"][0,0]),
                dx_base_total=float(tr["base_xyz"][-1,0]-tr["base_xyz"][0,0]),
                mean_ball_vx_body=row["mean_ball_vx_body"],clip_ratio=ev["clip_ratio"],
                initial_velocity=row["initial_base_velocity_xy_m_s"])
