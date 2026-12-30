"""Go2 balancing and commanded walking on a free rigid ball, v2 (Isaac Lab 2.1 / Isaac Sim 4.5).

v2 keeps the v1 54-dim state observation and adds:
  * 3-dim body-frame command (commanded ball horizontal velocity + commanded base yaw rate)
  * command tracking rewards (ball velocity, base velocity, base yaw rate)
  * gait reward (feet air time on landing) and foot slip penalty
  * DrEureka globe_walking style domain randomization (ball mass/inertia/friction/restitution/drag,
    robot friction/restitution/payload mass/motor strength, action latency, pushes on robot and ball)

The ball is still a free rigid sphere (same geometry and nominal constants as v1). Ball radius is
not randomized per environment (per-env geometry is not supported with replicated physics).
"""

from __future__ import annotations

import math

import torch
import omni.usd
from pxr import Gf, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG

if __package__:
    from . import ball_contract_v2 as io
else:
    import ball_contract_v2 as io


def _actuator(pattern, limit):
    # Explicit PD is recomputed at every physics step from a held target angle.
    return IdealPDActuatorCfg(
        joint_names_expr=[pattern],
        stiffness=io.KP,
        damping=io.KD,
        armature=0.01,
        effort_limit=limit,
        effort_limit_sim=limit,
    )


def _in_body(q_wxyz: torch.Tensor, vector_w: torch.Tensor) -> torch.Tensor:
    """Rotate a world vector by the inverse of a unit body-to-world quaternion."""
    xyz = q_wxyz[:, 1:4]
    cross = 2.0 * torch.cross(xyz, vector_w, dim=-1)
    return vector_w - q_wxyz[:, :1] * cross + torch.cross(xyz, cross, dim=-1)


@configclass
class BallEnvV2Cfg(DirectRLEnvCfg):
    decimation = io.DECIMATION
    episode_length_s = 30.0
    action_space = io.ACT_DIM
    observation_space = io.OBS_DIM
    state_space = 0
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=io.PHYSICS_DT, render_interval=io.DECIMATION,
    )
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=512, env_spacing=5.0, replicate_physics=True,
    )
    robot: ArticulationCfg = UNITREE_GO2_CFG.replace(
        prim_path="/World/envs/env_.*/Robot",
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, io.BASE_Z),
            joint_pos=dict(zip(io.JOINT_NAMES, io.HOME)),
            joint_vel={".*": 0.0},
        ),
        actuators={
            "hips": _actuator(".*_hip_joint", io.EFFORT_LIMITS[0]),
            "thighs": _actuator(".*_thigh_joint", io.EFFORT_LIMITS[1]),
            "calves": _actuator(".*_calf_joint", io.EFFORT_LIMITS[2]),
        },
    )
    ball: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Ball",
        spawn=sim_utils.SphereCfg(
            radius=io.BALL_RADIUS,
            mass_props=sim_utils.MassPropertiesCfg(mass=io.BALL_MASS),
            collision_props=sim_utils.CollisionPropertiesCfg(
                contact_offset=0.005, rest_offset=0.0,
            ),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=False, disable_gravity=False,
                linear_damping=0.0, angular_damping=0.0,
                max_depenetration_velocity=2.0,
                solver_position_iteration_count=8, solver_velocity_iteration_count=2,
            ),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.0, dynamic_friction=1.0, restitution=0.0,
                friction_combine_mode="multiply",
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.08, 0.6, 0.55)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, io.BALL_RADIUS)),
    )
    initial_speed_bound: float = 0.025
    initial_height_offset: float = 0.0
    contact_diagnostics: bool = True  # v2 needs foot contacts for gait/slip rewards

    # ---- command ----
    command_lin_range: float = io.COMMAND_LIN_LIMIT
    command_yaw_range: float = io.COMMAND_YAW_LIMIT
    command_resample_s: float = 5.0
    zero_command_prob: float = 0.25
    zero_yaw_prob: float = 0.5

    # ---- domain randomization (DrEureka globe_walking ranges, sampled once per env) ----
    enable_dr: bool = True
    dr_ball_mass_range: tuple = (1.0, 3.0)
    dr_ball_friction_range: tuple = (0.5, 2.5)
    dr_ball_restitution_range: tuple = (0.4, 0.9)
    dr_ball_drag_range: tuple = (0.1, 0.5)
    dr_robot_friction_range: tuple = (0.1, 1.0)
    dr_robot_restitution_range: tuple = (0.2, 0.8)
    dr_robot_payload_mass_range: tuple = (0.0, 3.0)
    dr_motor_strength_range: tuple = (0.95, 1.05)
    dr_latency_steps_range: tuple = (0, 2)       # policy steps of 20 ms
    dr_push_robot_interval_s: float = 15.0
    dr_robot_push_vel_range: tuple = (0.1, 0.4)
    dr_push_ball_interval_s: float = 10.0
    dr_ball_push_vel_range: tuple = (0.1, 0.4)

    # ---- reward weights ----
    w_upright: float = 2.0
    w_centered: float = 2.0
    w_height: float = 0.5
    w_quiet_ball: float = 0.2
    w_quiet_body: float = 0.3
    w_smooth: float = 0.25
    w_action: float = 0.10
    w_vel_track: float = 2.0
    w_base_track: float = 1.0
    w_yaw_track: float = 0.5
    w_gait: float = 2.0
    w_slip: float = 0.1
    vel_track_sigma: float = 0.15   # m/s
    yaw_track_sigma: float = 0.25   # rad/s
    slip_sigma: float = 0.3         # m/s
    contact_threshold_n: float = 1.0


class BallEnvV2(DirectRLEnv):
    cfg: BallEnvV2Cfg

    def __init__(self, cfg: BallEnvV2Cfg, render_mode=None, **kwargs):
        if cfg.contact_diagnostics:
            cfg.robot.spawn.activate_contact_sensors = True
        super().__init__(cfg, render_mode=render_mode, **kwargs)
        names = list(self.robot.joint_names)
        if len(names) != io.ACT_DIM or set(names) != set(io.JOINT_NAMES):
            raise ValueError(f"Expected named Go2 joints {io.JOINT_NAMES}. Found {names}")
        self.joint_ids = torch.tensor(
            [names.index(name) for name in io.JOINT_NAMES], dtype=torch.long, device=self.device,
        )
        self.home = torch.tensor(io.HOME, dtype=torch.float32, device=self.device)
        self.ball_neutral_b = torch.tensor(io.BALL_NEUTRAL_B, device=self.device)
        self.actions = torch.zeros((self.num_envs, io.ACT_DIM), device=self.device)
        self.previous_actions = torch.zeros_like(self.actions)
        self.targets = self.home.expand_as(self.actions).clone()
        self._cmd_scale = torch.tensor(io.COMMAND_SCALE, dtype=torch.float32, device=self.device)

        # foot ids for contact sensor and body velocity
        self.foot_ids = []
        if self.cfg.contact_diagnostics:
            body_names = list(self.contacts.body_names)
            self.foot_ids = [
                i for i, name in enumerate(body_names)
                if name.lower().endswith(("_foot", "_foot_link"))
            ]
            if len(self.foot_ids) != 4:
                raise RuntimeError(f"Expected 4 foot contact bodies, found {body_names}")
        robot_bodies = list(self.robot.data.body_names)
        self.foot_body_ids = [
            i for i, name in enumerate(robot_bodies)
            if name.lower().endswith(("_foot", "_foot_link"))
        ]
        if len(self.foot_body_ids) != 4:
            raise RuntimeError(f"Expected 4 foot bodies, found {robot_bodies}")
        self.base_body_idx = robot_bodies.index("base") if "base" in robot_bodies else 0

        # command buffers
        self.commands = torch.zeros((self.num_envs, io.COMMAND_DIM), device=self.device)
        self.command_timer = torch.zeros(self.num_envs, device=self.device)
        self._sample_commands(torch.arange(self.num_envs, device=self.device))

        # gait / slip buffers
        self.feet_air_time = torch.zeros((self.num_envs, len(self.foot_ids)), device=self.device)
        self.last_contact = torch.zeros(
            (self.num_envs, len(self.foot_ids)), dtype=torch.bool, device=self.device)

        # push timers
        self.push_timer_robot = torch.zeros(self.num_envs, device=self.device)
        self.push_timer_ball = torch.zeros(self.num_envs, device=self.device)

        # domain randomization (also sets latency)
        self.dr = {}
        self.action_latency = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        if self.cfg.enable_dr:
            self._apply_domain_randomization()
        self.max_latency = int(self.action_latency.max().item()) if self.num_envs > 0 else 0
        self._action_history = [torch.zeros_like(self.actions) for _ in range(self.max_latency + 1)]

    # ------------------------------------------------------------------ scene
    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot)
        self.ball = RigidObject(self.cfg.ball)
        # Author diagonal inertia of a spherical shell, instead of PhysX's solid default.
        stage = omni.usd.get_context().get_stage()
        source = stage.GetPrimAtPath("/World/envs/env_0/Ball")
        if not source.IsValid():
            raise RuntimeError("Ball spawn did not create env_0/Ball")
        inertia = (2.0 / 3.0) * io.BALL_MASS * io.BALL_RADIUS ** 2
        UsdPhysics.MassAPI.Apply(source).CreateDiagonalInertiaAttr().Set(Gf.Vec3f(inertia))
        ground = sim_utils.GroundPlaneCfg(
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=0.85, dynamic_friction=0.85,
                restitution=0.0, friction_combine_mode="multiply",
            )
        )
        ground.func("/World/ground", ground)
        self.scene.clone_environments(copy_from_source=False)
        if str(self.device).startswith("cpu"):
            self.scene.filter_collisions(global_prim_paths=["/World/ground"])
        self.scene.articulations["robot"] = self.robot
        self.scene.rigid_objects["ball"] = self.ball
        if self.cfg.contact_diagnostics:
            self.contacts = ContactSensor(ContactSensorCfg(
                prim_path="/World/envs/env_.*/Robot/.*", update_period=0.0,
                history_length=1, track_air_time=False,
            ))
            self.scene.sensors["contacts"] = self.contacts
        light = sim_utils.DomeLightCfg(intensity=1800.0)
        light.func("/World/Light", light)

    # ------------------------------------------------------------------ domain randomization
    def _u(self, low, high, shape):
        return torch.rand(shape, device="cpu", dtype=torch.float32) * (float(high) - float(low)) + float(low)

    def _apply_domain_randomization(self):
        cfg = self.cfg
        n = self.num_envs
        env_ids = torch.arange(n, dtype=torch.long, device="cpu")
        # --- ball mass and shell inertia (I = 2/3 m R^2) ---
        ball_mass = self._u(*cfg.dr_ball_mass_range, (n,))
        masses = self.ball.root_physx_view.get_masses().clone()
        masses[:, 0] = ball_mass.to(device=masses.device, dtype=masses.dtype)
        self.ball.root_physx_view.set_masses(masses, env_ids)
        nominal_inertia = (2.0 / 3.0) * io.BALL_MASS * io.BALL_RADIUS ** 2
        inertia = (2.0 / 3.0) * ball_mass * io.BALL_RADIUS ** 2
        inertias = self.ball.root_physx_view.get_inertias().clone()
        inertias = inertias * (inertia / nominal_inertia).to(device=inertias.device, dtype=inertias.dtype).view(n, *([1] * (inertias.dim() - 1)))
        self.ball.root_physx_view.set_inertias(inertias, env_ids)
        # --- ball material (static friction, dynamic friction, restitution) ---
        ball_friction = self._u(*cfg.dr_ball_friction_range, (n,))
        ball_restitution = self._u(*cfg.dr_ball_restitution_range, (n,))
        mats = self.ball.root_physx_view.get_material_properties().clone()
        squeezed = mats.dim() == 2
        if squeezed:
            mats = mats.unsqueeze(1)
        mats[:, :, 0] = ball_friction.to(device=mats.device, dtype=mats.dtype)[:, None]
        mats[:, :, 1] = ball_friction.to(device=mats.device, dtype=mats.dtype)[:, None]
        mats[:, :, 2] = ball_restitution.to(device=mats.device, dtype=mats.dtype)[:, None]
        self.ball.root_physx_view.set_material_properties(mats.squeeze(1) if squeezed else mats, env_ids)
        # --- robot material ---
        robot_friction = self._u(*cfg.dr_robot_friction_range, (n,))
        robot_restitution = self._u(*cfg.dr_robot_restitution_range, (n,))
        rmats = self.robot.root_physx_view.get_material_properties().clone()
        rsqueezed = rmats.dim() == 2
        if rsqueezed:
            rmats = rmats.unsqueeze(1)
        rmats[:, :, 0] = robot_friction.to(device=rmats.device, dtype=rmats.dtype)[:, None]
        rmats[:, :, 1] = robot_friction.to(device=rmats.device, dtype=rmats.dtype)[:, None]
        rmats[:, :, 2] = robot_restitution.to(device=rmats.device, dtype=rmats.dtype)[:, None]
        self.robot.root_physx_view.set_material_properties(rmats.squeeze(1) if rsqueezed else rmats, env_ids)
        # --- payload mass added to the base body ---
        payload = self._u(*cfg.dr_robot_payload_mass_range, (n,))
        rmasses = self.robot.root_physx_view.get_masses().clone()
        rmasses[:, self.base_body_idx] += payload.to(device=rmasses.device, dtype=rmasses.dtype)
        self.robot.root_physx_view.set_masses(rmasses, env_ids)
        # --- motor strength scales PD gains ---
        strength = self._u(*cfg.dr_motor_strength_range, (n, 1)).to(self.device)
        for act in self.robot.actuators.values():
            act.stiffness = act.stiffness * strength
            act.damping = act.damping * strength
        # --- ball drag (quadratic, xy only) ---
        ball_drag = self._u(*cfg.dr_ball_drag_range, (n,)).to(self.device)
        self._ball_drag = ball_drag
        # --- action latency in policy steps ---
        lo, hi = cfg.dr_latency_steps_range
        self.action_latency = torch.randint(int(lo), int(hi) + 1, (n,), device=self.device, dtype=torch.long)
        self.dr = {
            "ball_mass_kg": ball_mass,
            "ball_friction": ball_friction,
            "ball_restitution": ball_restitution,
            "ball_drag": ball_drag.cpu(),
            "robot_friction": robot_friction,
            "robot_restitution": robot_restitution,
            "robot_payload_mass_kg": payload,
            "motor_strength": strength.cpu().squeeze(-1),
            "latency_steps": self.action_latency.cpu().float(),
        }

    def dr_summary(self):
        out = {}
        for key, value in self.dr.items():
            v = value.float()
            out[key] = {"min": float(v.min()), "max": float(v.max()), "mean": float(v.mean())}
        return out

    # ------------------------------------------------------------------ commands
    def _sample_commands(self, env_ids):
        n = len(env_ids)
        if n == 0:
            return
        zero = torch.rand(n, device=self.device) < self.cfg.zero_command_prob
        mag = torch.rand(n, device=self.device) * self.cfg.command_lin_range
        ang = torch.rand(n, device=self.device) * (2.0 * math.pi)
        vx = torch.where(zero, torch.zeros_like(mag), mag * torch.cos(ang))
        vy = torch.where(zero, torch.zeros_like(mag), mag * torch.sin(ang))
        yaw_zero = torch.rand(n, device=self.device) < self.cfg.zero_yaw_prob
        yaw = torch.where(yaw_zero, torch.zeros_like(mag),
                          (torch.rand(n, device=self.device) * 2.0 - 1.0) * self.cfg.command_yaw_range)
        self.commands[env_ids, 0] = vx
        self.commands[env_ids, 1] = vy
        self.commands[env_ids, 2] = yaw

    # ------------------------------------------------------------------ step hooks
    def _pre_physics_step(self, actions):
        clipped = actions.clamp(-1.0, 1.0)
        self._action_history.insert(0, clipped.clone())
        if len(self._action_history) > self.max_latency + 1:
            self._action_history.pop()
        if self.max_latency > 0:
            applied = torch.zeros_like(clipped)
            for lag in range(self.max_latency + 1):
                mask = self.action_latency == lag
                if mask.any():
                    idx = min(lag, len(self._action_history) - 1)
                    applied[mask] = self._action_history[idx][mask]
        else:
            applied = clipped
        self.previous_actions.copy_(self.actions)
        self.actions.copy_(applied)
        self.targets[:] = self.home + io.ACTION_SCALE * self.actions

        # command resampling
        self.command_timer += self.step_dt
        due = self.command_timer >= self.cfg.command_resample_s
        if due.any():
            idx = torch.nonzero(due, as_tuple=False).squeeze(-1)
            self.command_timer[idx] = 0.0
            self._sample_commands(idx)

        # random pushes (DrEureka style velocity impulses)
        if self.cfg.enable_dr:
            self.push_timer_robot += self.step_dt
            due_r = self.push_timer_robot >= self.cfg.dr_push_robot_interval_s
            if due_r.any():
                idx = torch.nonzero(due_r, as_tuple=False).squeeze(-1)
                self.push_timer_robot[idx] = 0.0
                vel = self.robot.data.root_vel_w[idx].clone()
                mag = (torch.rand(len(idx), device=self.device)
                       * (self.cfg.dr_robot_push_vel_range[1] - self.cfg.dr_robot_push_vel_range[0])
                       + self.cfg.dr_robot_push_vel_range[0])
                ang = torch.rand(len(idx), device=self.device) * (2.0 * math.pi)
                vel[:, 0] += mag * torch.cos(ang)
                vel[:, 1] += mag * torch.sin(ang)
                self.robot.write_root_velocity_to_sim(vel, env_ids=idx)
            self.push_timer_ball += self.step_dt
            due_b = self.push_timer_ball >= self.cfg.dr_push_ball_interval_s
            if due_b.any():
                idx = torch.nonzero(due_b, as_tuple=False).squeeze(-1)
                self.push_timer_ball[idx] = 0.0
                vel = self.ball.data.root_vel_w[idx].clone()
                mag = (torch.rand(len(idx), device=self.device)
                       * (self.cfg.dr_ball_push_vel_range[1] - self.cfg.dr_ball_push_vel_range[0])
                       + self.cfg.dr_ball_push_vel_range[0])
                ang = torch.rand(len(idx), device=self.device) * (2.0 * math.pi)
                vel[:, 0] += mag * torch.cos(ang)
                vel[:, 1] += mag * torch.sin(ang)
                self.ball.write_root_velocity_to_sim(vel, env_ids=idx)

    def _apply_action(self):
        self.robot.set_joint_position_target(self.targets, joint_ids=self.joint_ids)
        if self.cfg.enable_dr and "ball_drag" in self.dr:
            v = self.ball.data.root_lin_vel_w[:, :2]
            f_world = torch.zeros((self.num_envs, 3), device=self.device)
            f_world[:, :2] = -self._ball_drag.unsqueeze(-1) * v * v.abs()
            f_local = _in_body(self.ball.data.root_quat_w, f_world).unsqueeze(1)
            self.ball.set_external_force_and_torque(
                f_local, torch.zeros_like(f_local))

    # ------------------------------------------------------------------ observations
    def _get_observations(self):
        r, s = self.robot.data, self.ball.data
        q = r.root_quat_w
        linear_velocity = getattr(r, "root_link_lin_vel_w", r.root_lin_vel_w)
        policy = torch.cat((
            r.root_ang_vel_b * 0.25,
            r.projected_gravity_b,
            r.joint_pos[:, self.joint_ids] - self.home,
            r.joint_vel[:, self.joint_ids] * 0.05,
            self.actions,
            _in_body(q, linear_velocity),
            _in_body(q, s.root_pos_w - r.root_pos_w) - self.ball_neutral_b,
            _in_body(q, s.root_lin_vel_w),
            _in_body(q, s.root_ang_vel_w) * 0.25,
            self.commands * self._cmd_scale,
        ), dim=-1)
        return {"policy": policy}

    def _get_dones(self):
        r, s = self.robot.data, self.ball.data
        delta = r.root_pos_w - s.root_pos_w
        failed = (
            (r.projected_gravity_b[:, 2] > -math.cos(math.radians(55)))
            | (delta[:, 2] < 0.55 * io.BALL_RADIUS)
            | (delta[:, 2] > 0.96)
            | (delta[:, :2].square().sum(-1) > 0.62 ** 2)
        )
        return failed, self.episode_length_buf >= self.max_episode_length

    def _get_rewards(self):
        cfg = self.cfg
        r, s = self.robot.data, self.ball.data
        q = r.root_quat_w
        delta = r.root_pos_w - s.root_pos_w
        upright = torch.exp(-8.0 * r.projected_gravity_b[:, :2].square().sum(-1))
        centered = torch.exp(-40.0 * delta[:, :2].square().sum(-1))
        height = torch.exp(-60.0 * (delta[:, 2] - 0.70).square())
        quiet_ball = torch.exp(-2.0 * s.root_lin_vel_w[:, :2].square().sum(-1))
        quiet_body = torch.exp(-0.5 * r.root_ang_vel_b.square().sum(-1))
        smoothness = (self.actions - self.previous_actions).square().mean(-1)
        action_size = self.actions.square().mean(-1)

        # command tracking
        linear_velocity = getattr(r, "root_link_lin_vel_w", r.root_lin_vel_w)
        v_ball_b = _in_body(q, s.root_lin_vel_w)
        v_base_b = _in_body(q, linear_velocity)
        cmd_v = self.commands[:, :2]
        cmd_yaw = self.commands[:, 2]
        err_ball = (v_ball_b[:, :2] - cmd_v).square().sum(-1)
        err_base = (v_base_b[:, :2] - cmd_v).square().sum(-1)
        vel_track = torch.exp(-err_ball / (cfg.vel_track_sigma ** 2))
        base_track = torch.exp(-err_base / (cfg.vel_track_sigma ** 2))
        yaw_track = torch.exp(-((r.root_ang_vel_b[:, 2] - cmd_yaw) ** 2) / (cfg.yaw_track_sigma ** 2))
        cmd_active = (cmd_v.norm(dim=-1) / 0.1).clamp(0.0, 1.0)

        # gait: feet air time on landing (only when a linear command is active)
        contact = self._foot_contacts()
        first = contact & (~self.last_contact)
        air_reward = (self.feet_air_time * first.float()).sum(-1).clamp(max=0.5)
        self.feet_air_time = torch.where(
            contact, torch.zeros_like(self.feet_air_time), self.feet_air_time + self.step_dt)
        self.last_contact = contact

        # slip: horizontal foot speed while in contact with the ball
        foot_vel = r.body_lin_vel_w[:, self.foot_body_ids, :2].norm(dim=-1)
        slip = torch.exp(-(foot_vel / cfg.slip_sigma) ** 2) * contact.float()
        slip = slip.mean(-1)

        quality = (
            0.5
            + cfg.w_upright * upright + cfg.w_centered * centered + cfg.w_height * height
            + cfg.w_quiet_ball * quiet_ball + cfg.w_quiet_body * quiet_body
            + cfg.w_vel_track * vel_track + cfg.w_base_track * base_track + cfg.w_yaw_track * yaw_track
            + cfg.w_gait * cmd_active * air_reward
            - cfg.w_smooth * smoothness - cfg.w_action * action_size
            - cfg.w_slip * slip
        )
        return self.step_dt * quality - self.reset_terminated.float()

    def _foot_contacts(self):
        forces = self.contacts.data.net_forces_w[:, self.foot_ids, :]
        return forces.norm(dim=-1) > self.cfg.contact_threshold_n

    # ------------------------------------------------------------------ reset
    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        super()._reset_idx(env_ids)
        if len(env_ids) == 0:
            return
        self.actions[env_ids] = 0
        self.previous_actions[env_ids] = 0
        self.targets[env_ids] = self.home
        self.command_timer[env_ids] = 0.0
        self._sample_commands(env_ids)
        self.feet_air_time[env_ids] = 0.0
        self.last_contact[env_ids] = False
        self.push_timer_robot[env_ids] = 0.0
        self.push_timer_ball[env_ids] = 0.0
        for hist in self._action_history:
            hist[env_ids] = 0.0
        origins = self.scene.env_origins[env_ids]
        ball_state = self.ball.data.default_root_state[env_ids].clone()
        ball_state[:, :3] += origins
        self.ball.write_root_pose_to_sim(ball_state[:, :7], env_ids=env_ids)
        self.ball.write_root_velocity_to_sim(ball_state[:, 7:], env_ids=env_ids)
        root_state = self.robot.data.default_root_state[env_ids].clone()
        root_state[:, :3] += origins
        root_state[:, 2] += self.cfg.initial_height_offset
        speed = self.cfg.initial_speed_bound
        root_state[:, 7:9].uniform_(-speed, speed)
        self.robot.write_root_pose_to_sim(root_state[:, :7], env_ids=env_ids)
        self.robot.write_root_velocity_to_sim(root_state[:, 7:], env_ids=env_ids)
        pos = self.robot.data.default_joint_pos[env_ids]
        vel = self.robot.data.default_joint_vel[env_ids]
        self.robot.write_joint_state_to_sim(pos, vel, env_ids=env_ids)
        self.robot.set_joint_position_target(pos, env_ids=env_ids)
