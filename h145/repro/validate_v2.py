import mujoco as mj
import numpy as np
import math
from pathlib import Path
from mjcf_io import load_scene

LEGS = ("FR", "FL", "RR", "RL")


SIM_DT = 0.002


CONTROL_DT = 0.02


SUBSTEPS = round(CONTROL_DT / SIM_DT)


def lookup(model, kind, name):
    idx = mj.mj_name2id(model, kind, name)
    if idx < 0:
        raise ValueError(f"{kind}: {name} missing from MJCF")
    return idx


class Scene:
    def __init__(self, path: Path, on_ball: bool, radius: float,
                 joint_damping: float | None = None,
                 joint_frictionloss: float | None = None):
        self.m = load_scene(path)
        self.d = mj.MjData(self.m)
        self.on_ball = on_ball
        self.radius = radius
        self.base = lookup(self.m, mj.mjtObj.mjOBJ_BODY, "base")
        self.floor = lookup(self.m, mj.mjtObj.mjOBJ_GEOM, "balance_floor")
        self.foot = [lookup(self.m, mj.mjtObj.mjOBJ_GEOM, f"balance_foot_{leg}") for leg in LEGS]
        self.ball = lookup(self.m, mj.mjtObj.mjOBJ_BODY, "balance_ball") if on_ball else -1
        self.sphere = lookup(self.m, mj.mjtObj.mjOBJ_GEOM, "balance_sphere") if on_ball else -1
        self.joints = [lookup(self.m, mj.mjtObj.mjOBJ_JOINT, f"{leg}_{part}_joint")
                       for leg in LEGS for part in ("hip", "thigh", "calf")]
        self.joint_names = [mj.mj_id2name(self.m, mj.mjtObj.mjOBJ_JOINT, j) for j in self.joints]
        self.qids = self.m.jnt_qposadr[self.joints]
        self.vids = self.m.jnt_dofadr[self.joints]
        # The pinned Menagerie MJCF has passive joint damping=2 and
        # frictionloss=0.2.  Keep that historical default unless the caller
        # explicitly requests an actuator-profile override for comparison
        # against Isaac's IdealPDActuatorCfg.
        if joint_damping is not None:
            self.m.dof_damping[self.vids] = float(joint_damping)
        if joint_frictionloss is not None:
            self.m.dof_frictionloss[self.vids] = float(joint_frictionloss)
        self.joint_damping = float(np.mean(self.m.dof_damping[self.vids]))
        self.joint_frictionloss = float(np.mean(self.m.dof_frictionloss[self.vids]))
        self.acts = []
        for j in self.joints:
            aids = np.flatnonzero(self.m.actuator_trnid[:, 0] == j)
            if len(aids) != 1:
                raise ValueError("Expected one actuator for each leg joint")
            self.acts.append(aids[0])
        self.targets = self.configure_pose()

    def initial_state(self):
        body_pos, ball_pos, _, foot_count, _, _ = self.sample()
        return dict(base_xyz_m=body_pos.tolist(), base_quaternion_wxyz=self.initial_qpos[3:7].tolist(),
                    joint_positions_rad=dict(zip(self.joint_names, self.targets.tolist())),
                    foot_centers_world_xyz_m={leg: self.d.geom_xpos[g].tolist() for leg, g in zip(LEGS, self.foot)},
                    foot_contact_count=foot_count, ball_xyz_m=ball_pos.tolist() if self.on_ball else None)

    def configure_pose(self):
        m, d = self.m, self.d
        mj.mj_resetDataKeyframe(m, d, lookup(m, mj.mjtObj.mjOBJ_KEY, "home"))
        mj.mj_forward(m, d)
        if self.on_ball:
            feet = d.geom_xpos[self.foot].copy()
            r_foot = m.geom_size[self.foot, 0]
            centers = feet.copy()
            # Nominal x/y stance, with each spherical foot tangent to the ball.
            centers[:, 2] = self.radius + np.sqrt(
                (self.radius + r_foot - .0006)**2 - np.sum(feet[:, :2]**2, axis=1))
            d.qpos[2] += float(np.mean(centers[:, 2] - feet[:, 2]))
            jac = np.zeros((3, m.nv))
            for _ in range(24):
                mj.mj_forward(m, d)
                for i, g in enumerate(self.foot):
                    sl = slice(i*3, i*3+3)
                    mj.mj_jac(m, d, jac, None, d.geom_xpos[g], m.geom_bodyid[g])
                    q = self.qids[sl]
                    j = self.joints[sl]
                    block = jac[:, self.vids[sl]]
                    err = centers[i] - d.geom_xpos[g]
                    step = block.T @ np.linalg.solve(block @ block.T + 1e-5*np.eye(3), err)
                    d.qpos[q] = np.clip(d.qpos[q] + np.clip(step, -.12, .12),
                                        m.jnt_range[j, 0], m.jnt_range[j, 1])
            mj.mj_forward(m, d)
            pose_error = float(np.max(np.linalg.norm(d.geom_xpos[self.foot] - centers, axis=1)))
            if pose_error > .005:
                raise RuntimeError(f"Feet could not reach configured ball, pose error {pose_error:.3f} m")
        self.initial_qpos = d.qpos.copy()
        return d.qpos[self.qids].copy()

    def position_hold(self):
        m, d = self.m, self.d
        for i, a in enumerate(self.acts):
            # A position-servo actuator accepts q_target. A motor takes torque.
            gain = m.actuator_gainprm[a, 0]
            if m.actuator_biastype[a] == mj.mjtBias.mjBIAS_AFFINE and np.isclose(m.actuator_biasprm[a, 1], -gain):
                u = self.targets[i]
            else:
                q = d.qpos[self.qids[i]]
                v = d.qvel[self.vids[i]]
                u = (45*(self.targets[i] - q) - 1.3*v) / m.actuator_gear[a, 0]
            if m.actuator_ctrllimited[a]:
                u = float(np.clip(u, *m.actuator_ctrlrange[a]))
            d.ctrl[a] = u

    def contacts(self):
        d = self.d
        support = self.sphere if self.on_ball else self.floor
        on_support, on_floor = set(), set()
        other_floor = False
        for k in range(d.ncon):
            c = d.contact[k]
            if c.efc_address < 0:
                continue
            a, b = int(c.geom1), int(c.geom2)
            for g, other in ((a, b), (b, a)):
                if g in self.foot and other == support:
                    on_support.add(g)
                if g in self.foot and other == self.floor:
                    on_floor.add(g)
                if g == self.floor and other not in self.foot and other != self.sphere:
                    other_floor = True
        return len(on_support), len(on_floor), other_floor

    def sample(self):
        d = self.d
        on_support, on_floor, body_floor = self.contacts()
        ball_xyz = d.xpos[self.ball].copy() if self.on_ball else np.zeros(3)
        base_xyz = d.xpos[self.base].copy()
        tilt_deg = math.degrees(math.acos(float(np.clip(d.xmat[self.base, 8], -1, 1))))
        return base_xyz, ball_xyz, tilt_deg, on_support, on_floor, body_floor

    def run(self, duration, seed, speed, push_force=0, push_time=5, push_duration=.12, tail=0,
            policy=None, command=(0.0, 0.0, 0.0), action_delay_steps=0):
        m, d = self.m, self.d
        mj.mj_resetData(m, d)
        d.qpos[:] = self.initial_qpos
        self.targets = self.initial_qpos[self.qids].copy()
        last_action = np.zeros(12, dtype=np.float32)
        pending_actions = []
        if action_delay_steps < 0:
            raise ValueError("action_delay_steps must be nonnegative")
        if action_delay_steps:
            pending_actions = [np.zeros(12, dtype=np.float32) for _ in range(action_delay_steps)]
        if policy is not None:
            from policy_io_v2 import observe
        rng = np.random.default_rng(seed)
        velocity_xy = rng.uniform(-speed, speed, size=2)
        d.qvel[:2] = velocity_xy
        direction = np.array(((1., 0.), (0., 1.), (-1., 0.), (0., -1.))[seed % 4])
        mj.mj_forward(m, d)
        start = self.sample()
        trace = []
        last_contact = 0.0
        reason = None
        fail_at = None
        applied_steps = 0
        time_limit = round(duration / CONTROL_DT)
        tail_frames = round(tail / CONTROL_DT)

        def capture():
            bp, gp, tilt, feet, floor, grounded = self.sample()
            # Keep the same body-frame quantities that the policy sees so the
            # validation report can show command tracking, rather than only a
            # final pass/fail flag.
            xmat = d.xmat[self.base].reshape(3, 3).T
            ball_vel = np.zeros(3)
            if self.on_ball:
                vel = np.empty(6, dtype=np.float64)
                mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_XBODY, self.ball, vel, 0)
                ball_vel = xmat @ vel[3:]
            base_vel = np.empty(6, dtype=np.float64)
            mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_XBODY, self.base, base_vel, 0)
            trace.append((float(d.time), d.qpos.copy(), bp, gp, tilt, feet, floor, grounded,
                          ball_vel, xmat @ base_vel[3:], float(base_vel[2])))
            return bp, gp, tilt, feet, floor, grounded

        capture()
        for tick in range(time_limit + tail_frames):
            if fail_at is None and tick >= time_limit:
                break
            if fail_at is not None and d.time >= fail_at + tail_frames*CONTROL_DT - 1e-7:
                break
            if policy is not None:
                obs = observe(self, last_action, command)
                raw_action = np.clip(policy.predict(obs), -1., 1.)
                pending_actions.append(raw_action)
                last_action = pending_actions.pop(0)
                self.targets = policy.commands(last_action)
            for _ in range(SUBSTEPS):
                self.position_hold()
                d.xfrc_applied[self.base] = 0
                if push_force and push_time - 1e-8 <= d.time < push_time + push_duration - 1e-8 and fail_at is None:
                    d.xfrc_applied[self.base, :2] = push_force*direction
                    applied_steps += 1
                mj.mj_step(m, d)
            mj.mj_forward(m, d)
            bp, gp, tilt, feet, floor, grounded = capture()
            if feet:
                last_contact = float(d.time)
            if fail_at is None:
                if grounded:
                    reason = "body_touched_floor"
                elif self.on_ball and floor:
                    reason = "foot_touched_floor"
                elif tilt > 55:
                    reason = "torso_tilt_over_55_deg"
                elif self.on_ball and bp[2] < gp[2] + .55*self.radius:
                    reason = "body_below_height_limit"
                elif d.time - last_contact > .25 + 1e-8:
                    reason = "no_support_contact_for_0.25_s"
                if reason:
                    fail_at = float(d.time)
        times, qpos, base_xyz, ball_xyz, tilt, support, floor_contact, grounded, ball_vel_body, base_vel_body, base_yaw_rate = map(np.asarray, zip(*trace))
        survived = duration if fail_at is None else float(fail_at)
        test = times <= survived + 1e-7
        drift = np.linalg.norm(ball_xyz[test, :2] - start[1][:2], axis=1)
        ball_vel_body = np.asarray(ball_vel_body, dtype=float)
        command_arr = np.asarray(command, dtype=float)
        ball_vel_xy = ball_vel_body[test, :2]
        command_rmse = float(np.sqrt(np.mean((ball_vel_xy - command_arr[:2]) ** 2)))
        out = dict(seed=seed, success=fail_at is None, survival_s=round(survived, 4), reason=reason,
                   initial_base_velocity_xy_m_s=velocity_xy.tolist(),
                   initial_contacts=start[3], maximum_ball_travel_m=round(float(np.max(drift)), 5),
                   mean_ball_velocity_body_xy_m_s=np.mean(ball_vel_xy, axis=0).round(5).tolist(),
                   peak_ball_speed_m_s=round(float(np.max(np.linalg.norm(ball_vel_body[test], axis=1))), 5),
                   ball_velocity_command_rmse_m_s=round(command_rmse, 5),
                   mean_foot_support_count=round(float(np.mean(support[test])), 5),
                   peak_tilt_deg=round(float(np.max(tilt[test])), 4),
                   push_direction_xy=direction.tolist() if push_force else None,
                   push_applied_s=round(applied_steps * SIM_DT, 4))
        return out, dict(times=times, qpos=qpos, base_xyz=base_xyz, ball_xyz=ball_xyz,
                         tilt_deg=tilt, feet_on_support=support, feet_on_floor=floor_contact,
                         body_on_floor=grounded, ball_velocity_body=ball_vel_body,
                         base_velocity_body=base_vel_body, base_yaw_rate=base_yaw_rate)
