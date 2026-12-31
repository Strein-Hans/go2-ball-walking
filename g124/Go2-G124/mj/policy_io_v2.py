import mujoco as mj
import numpy as np
from isaac.ball_contract_v2 import (
    JOINT_NAMES, COMMAND_DIM, COMMAND_LIN_LIMIT, COMMAND_YAW_LIMIT,
    HOME, BALL_NEUTRAL_B, COMMAND_SCALE, OBS_DIM,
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
