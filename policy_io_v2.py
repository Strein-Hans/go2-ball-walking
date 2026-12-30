"""MuJoCo adapter for the trained Go2 ball policy v2.

The v2 actor has the exact 54 state values used by :mod:`policy_io` and a
three-value command appended to the end.  Commands are physical values in the
robot body frame.  This module deliberately stays separate from the v1
adapter so an old 54-dimensional policy cannot be loaded by accident.
"""
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from isaac.ball_contract_v2 import (
    ACTION_SCALE, ACT_DIM, BALL_NEUTRAL_B, COMMAND_DIM, COMMAND_LIN_LIMIT,
    COMMAND_YAW_LIMIT, CONTRACT, HOME, JOINT_NAMES, OBS_DIM, COMMAND_SCALE,
)


def body_velocity(m, d, body):
    """Return angular and linear velocity at an XBODY origin in world frame."""
    vel = np.empty(6, dtype=np.float64)
    mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_XBODY, body, vel, 0)
    return vel


def observe(scene, previous_action, command=(0.0, 0.0, 0.0)):
    """Build the 57-value v2 observation for one MuJoCo control step.

    ``command`` is ``(vx, vy, yaw_rate)`` in m/s, m/s and rad/s in the current
    base frame.  It is clipped to the limits used by Isaac and multiplied by
    the contract's observation scales before being appended.
    """
    if not scene.on_ball or list(JOINT_NAMES) != scene.joint_names:
        raise ValueError("Expected the matching 12-joint Go2 and ball scene.")
    cmd = np.asarray(command, dtype=np.float64).reshape(-1)
    if cmd.size != COMMAND_DIM or not np.isfinite(cmd).all():
        raise ValueError("Command must contain finite vx, vy and yaw_rate values.")
    cmd = np.array(cmd, copy=True)
    cmd[:2] = np.clip(cmd[:2], -COMMAND_LIN_LIMIT, COMMAND_LIN_LIMIT)
    cmd[2] = np.clip(cmd[2], -COMMAND_YAW_LIMIT, COMMAND_YAW_LIMIT)
    d = scene.d
    world_to_body = d.xmat[scene.base].reshape(3, 3).T
    robot_vel = body_velocity(scene.m, d, scene.base)
    ball_vel = body_velocity(scene.m, d, scene.ball)
    state = np.concatenate((
        (world_to_body @ robot_vel[:3]) * .25,
        -world_to_body[:, 2],
        d.qpos[scene.qids] - np.asarray(HOME),
        d.qvel[scene.vids] * .05,
        np.asarray(previous_action, dtype=np.float64),
        world_to_body @ robot_vel[3:],
        world_to_body @ (d.xpos[scene.ball] - d.xpos[scene.base]) - np.asarray(BALL_NEUTRAL_B),
        world_to_body @ ball_vel[3:],
        (world_to_body @ ball_vel[:3]) * .25,
        cmd * np.asarray(COMMAND_SCALE),
    )).astype(np.float32)
    if state.shape != (OBS_DIM,):
        raise ValueError(f"Invalid v2 observation shape {state.shape}.")
    if not np.isfinite(state).all():
        raise ValueError("Invalid v2 observation.")
    return state


class Policy:
    """Load and validate one exported ``go2-ball-57-v2`` ONNX package."""
    def __init__(self, folder):
        import onnxruntime as ort
        folder = Path(folder)
        source = json.loads((folder / "contract.json").read_text(encoding="utf-8"))
        if source != CONTRACT:
            raise ValueError("Policy contract differs from v2. Check the source before running.")
        model = (folder / "policy.onnx").read_bytes()
        self.sha256 = hashlib.sha256(model).hexdigest()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0]
        self.output = self.session.get_outputs()[0]
        if self.input.shape != [1, OBS_DIM] or self.output.shape != [1, ACT_DIM]:
            raise ValueError("Unexpected v2 ONNX input or output shape.")
        samples = json.loads((folder / "samples.json").read_text(encoding="utf-8"))
        if len(samples) < 5:
            raise ValueError("Missing reference samples from Isaac.")
        errors = []
        for sample in samples:
            obs = np.asarray(sample["obs"], dtype=np.float32)
            if obs.shape != (OBS_DIM,):
                raise ValueError("Reference sample has the wrong v2 observation size.")
            action = self.predict(obs)
            np.testing.assert_allclose(action, sample["action"], atol=1e-5, rtol=1e-4)
            np.testing.assert_allclose(self.commands(action), sample["command_rad"], atol=1e-5, rtol=1e-4)
            errors.append(float(np.max(np.abs(action - np.asarray(sample["action"])))) )
        self.max_sample_error = max(errors)
        self.checked_samples = len(samples)

    def predict(self, obs):
        obs = np.asarray(obs, dtype=np.float32)
        if obs.shape != (OBS_DIM,):
            raise ValueError(f"Expected v2 observation shape {(OBS_DIM,)}, got {obs.shape}.")
        y = self.session.run([self.output.name], {self.input.name: obs.reshape(1, OBS_DIM)})[0][0]
        if not np.isfinite(y).all():
            raise ValueError("Non-finite action.")
        return y

    @staticmethod
    def commands(action):
        return np.asarray(HOME) + ACTION_SCALE * np.clip(action, -1, 1)

