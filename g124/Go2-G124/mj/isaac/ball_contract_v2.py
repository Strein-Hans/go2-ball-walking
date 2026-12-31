"""Portable policy interface v2 for Go2 balancing and commanded walking on a free ball.

v2 = v1 (go2-ball-54-v1) 54-dim state observation + 3-dim body-frame command:
    [commanded ball horizontal velocity (body frame, m/s) x 2.0, y 2.0,
     commanded base yaw rate (body frame, rad/s) x 1.0]

The command is the desired horizontal velocity of the ball centre in the robot body frame
(the robot walks on the ball to drive the ball along the commanded direction and follows it),
plus a desired base yaw rate. Zero command means "stand still" (v1 behaviour).
Joint order, action scaling, PD gains, timing and ball constants are identical to v1.
"""

JOINT_NAMES = tuple(
    f"{leg}_{segment}_joint"
    for leg in ("FR", "FL", "RR", "RL")
    for segment in ("hip", "thigh", "calf")
)
HOME = (
    0.0, 0.9015705279968405, -1.8031226430832907,
    0.0, 0.9015705279968405, -1.8031226430832907,
    0.0, 0.8984275520291647, -1.7968734455228956,
    0.0, 0.8984275520291647, -1.7968734455228956,
)
PHYSICS_DT = 0.002
DECIMATION = 10
ACTION_SCALE = 0.25
KP, KD = 45.0, 1.3
EFFORT_LIMITS = (23.7, 23.7, 45.43) * 4
BALL_RADIUS = 0.5
BALL_MASS = 1.5
BASE_Z = 1.2292856504982903
BALL_NEUTRAL_B = (0.0, 0.0, BALL_RADIUS - BASE_Z)

# Command (body frame, horizontal). Units: m/s for vx/vy, rad/s for yaw rate.
COMMAND_NAMES = (
    "commanded_ball_velocity_body_x_m_s_x2.0",
    "commanded_ball_velocity_body_y_m_s_x2.0",
    "commanded_base_yaw_rate_rad_s_x1.0",
)
COMMAND_SCALE = (2.0, 2.0, 1.0)
COMMAND_DIM = len(COMMAND_NAMES)
COMMAND_LIN_LIMIT = 0.3   # |vx_cmd|, |vy_cmd| <= 0.3 m/s
COMMAND_YAW_LIMIT = 0.5   # |yaw_cmd| <= 0.5 rad/s

STATE_OBSERVATIONS = (
    ("base_angular_velocity_body_rad_s_x0.25", 3),
    ("projected_gravity_body_unit", 3),
    ("joint_position_minus_home_rad", 12),
    ("joint_velocity_rad_s_x0.05", 12),
    ("previous_clipped_action", 12),
    ("base_linear_velocity_body_m_s", 3),
    ("ball_minus_base_position_body_m_minus_neutral", 3),
    ("ball_linear_velocity_world_rotated_into_base_m_s", 3),
    ("ball_angular_velocity_world_rotated_into_base_rad_s_x0.25", 3),
)
OBSERVATIONS = STATE_OBSERVATIONS + (
    ("commanded_ball_velocity_body_x_m_s_x2.0", 1),
    ("commanded_ball_velocity_body_y_m_s_x2.0", 1),
    ("commanded_base_yaw_rate_rad_s_x1.0", 1),
)
STATE_OBS_DIM = sum(n for _, n in STATE_OBSERVATIONS)  # 54
OBS_DIM = sum(n for _, n in OBSERVATIONS)             # 57
ACT_DIM = len(JOINT_NAMES)

CONTRACT = {
    "version": "go2-ball-57-v2",
    "base_version": "go2-ball-54-v1",
    "joint_names": list(JOINT_NAMES),
    "q_home": list(HOME),
    "observation_dim": OBS_DIM,
    "state_observation_dim": STATE_OBS_DIM,
    "command_dim": COMMAND_DIM,
    "observations": [{"name": key, "width": n} for key, n in OBSERVATIONS],
    "command": {
        "names": list(COMMAND_NAMES),
        "frame": "robot base frame (body frame), horizontal components",
        "scale": list(COMMAND_SCALE),
        "units": ["m/s", "m/s", "rad/s"],
        "limits": {"lin_vel_xy_m_s": COMMAND_LIN_LIMIT, "yaw_rate_rad_s": COMMAND_YAW_LIMIT},
        "semantics": ("commanded horizontal velocity of the ball centre in the robot body frame and "
                      "commanded base yaw rate; zero command means stand still"),
    },
    "ball_neutral_body_m": list(BALL_NEUTRAL_B),
    "action_dim": ACT_DIM,
    "action_clip": [-1.0, 1.0],
    "action_scale": ACTION_SCALE,
    "kp": KP,
    "kd": KD,
    "effort_limits_nm": list(EFFORT_LIMITS),
    "physics_dt_s": PHYSICS_DT,
    "decimation": DECIMATION,
    "control_hz": 1.0 / (PHYSICS_DT * DECIMATION),
    "ball_radius_m": BALL_RADIUS,
    "ball_mass_kg": BALL_MASS,
    "base_world_height_m": BASE_Z,
    "privileged_ball_state": True,
    "mujoco_adapter": "not implemented: v2 has no policy_io/validate adaptation on the MuJoCo side; not a deployable policy",
    "status": "training-side draft (v2)",
}
