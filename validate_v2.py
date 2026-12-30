"""MuJoCo v2 sim-to-sim validation for commanded Go2 balancing on a ball."""

import argparse
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from mjcf_io import load_scene
from isaac.ball_contract_v2 import COMMAND_LIN_LIMIT, COMMAND_YAW_LIMIT

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "third_party" / "unitree_go2" / "go2.xml"
LEGS = ("FR", "FL", "RR", "RL")
SIM_DT = 0.002
CONTROL_DT = 0.02
SUBSTEPS = round(CONTROL_DT / SIM_DT)


def fmt(values):
    return " ".join(f"{float(value):.10g}" for value in values)


def tag(parent, element, **attrs):
    return ET.SubElement(parent, element, {k: str(v) for k, v in attrs.items()})


def lookup(model, kind, name):
    idx = mj.mj_name2id(model, kind, name)
    if idx < 0:
        raise ValueError(f"{kind}: {name} missing from MJCF")
    return idx


def build_scene(out: Path, on_ball: bool, radius: float, mass: float):
    if not SOURCE.is_file():
        raise FileNotFoundError("Pinned Go2 model missing. Run fetch_assets.py first.")
    tree = ET.parse(SOURCE)
    root = tree.getroot()
    root.set("model", "Go2 free ball" if on_ball else "Go2 floor control")
    compiler = root.find("compiler")
    compiler.set("meshdir", Path(os.path.relpath(SOURCE.parent / "assets", out.parent)).as_posix())
    option = root.find("option")
    if option is None:
        option = tag(root, "option")
    option.attrib.update(timestep=str(SIM_DT), integrator="implicitfast")
    world = root.find("worldbody")
    body = world.find("body[@name='base']")
    for geom in body.iter("geom"):
        if geom.get("class") != "foot":
            continue
        parent = next(e for e in body.iter("body") if geom in list(e))
        leg = parent.get("name", "").split("_", 1)[0].upper()
        if leg in LEGS:
            geom.set("name", f"balance_foot_{leg}")
    assets = root.find("asset")
    tag(assets, "texture", name="balance_sky", type="skybox", builtin="gradient",
        rgb1=".24 .36 .48", rgb2=".045 .075 .12", width=256, height=256)
    tag(assets, "texture", name="balance_floor_tex", type="2d", builtin="checker",
        rgb1=".20 .24 .29", rgb2=".255 .30 .36", width=256, height=256)
    tag(assets, "material", name="balance_floor_mat", texture="balance_floor_tex",
        texrepeat="8 8", texuniform="true", reflectance=".07")
    tag(world, "geom", name="balance_floor", type="plane", size="5 5 .05",
        material="balance_floor_mat", friction=".9 .005 .0001", margin="0")
    tag(world, "light", pos="0 -2 4", dir="0 .3 -1", diffuse=".9 .88 .85",
        directional="true", castshadow="true")
    tag(world, "light", pos="0 3 3", dir="0 -.6 -1", diffuse=".32 .40 .55", directional="true")
    if on_ball:
        tag(assets, "texture", name="balance_ball_tex", type="cube", builtin="checker",
            rgb1=".055 .52 .54", rgb2=".10 .68 .62", width=128, height=128)
        tag(assets, "material", name="balance_ball_mat", texture="balance_ball_tex",
            specular=".3", shininess=".28")
        ball = tag(world, "body", name="balance_ball", pos=fmt((0, 0, radius)))
        tag(ball, "freejoint", name="balance_ball_joint")
        inertia = (2.0 / 3.0) * mass * radius**2
        tag(ball, "inertial", pos="0 0 0", mass=mass, diaginertia=fmt([inertia] * 3))
        tag(ball, "geom", name="balance_sphere", type="sphere", size=radius,
            material="balance_ball_mat", condim=4, priority=2, friction="1.0 .008 .0002",
            margin="0", solref=".012 1", solimp=".9 .95 .002")
        for key in root.findall("keyframe/key"):
            if key.get("qpos"):
                key.set("qpos", key.get("qpos") + " " + fmt((0, 0, radius, 1, 0, 0, 0)))
            if key.get("qvel"):
                key.set("qvel", key.get("qvel") + " 0 0 0 0 0 0")
        contact = root.find("contact")
        if contact is None:
            contact = tag(root, "contact")
        tag(contact, "pair", geom1="balance_sphere", geom2="balance_floor", condim=4,
            friction=".85 .85 .008 .0002 .0002", margin="0", gap="0",
            solref=".012 1", solimp=".9 .95 .002")
    target = np.array([0., 0., radius + .22 if on_ball else .25])
    eye = target + np.array([2.0, -2.50, 1.35 if on_ball else 1.10])
    toward_eye = (eye - target) / np.linalg.norm(eye - target)
    right = np.cross([0, 0, 1], toward_eye)
    right /= np.linalg.norm(right)
    up = np.cross(toward_eye, right)
    tag(world, "camera", name="demo", mode="fixed", pos=fmt(eye),
        xyaxes=fmt(np.r_[right, up]), fovy=37)
    visual = root.find("visual")
    if visual is None:
        visual = tag(root, "visual")
    glob = visual.find("global")
    if glob is None:
        glob = tag(visual, "global")
    glob.attrib.update(offwidth="1280", offheight="720")
    out.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree, space="  ")
    tree.write(out, encoding="utf-8", xml_declaration=True)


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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=["floor", "ball", "push"], default="ball")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--policy", type=Path, help="Folder with exported ONNX, contract and Isaac reference samples")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--duration", type=float, default=30)
    p.add_argument("--speed", type=float, default=.025, help="Initial ±m/s torso velocity in each horizontal axis")
    p.add_argument("--radius", type=float, default=.5)
    p.add_argument("--mass", type=float, default=1.5)
    p.add_argument("--push-force", type=float, default=12)
    p.add_argument("--push-time", type=float, default=5)
    p.add_argument("--push-duration", type=float, default=.12)
    p.add_argument("--replay-tail", type=float, default=1.5)
    p.add_argument("--joint-damping", type=float, default=None,
                   help="Override passive MuJoCo joint damping for all 12 joints")
    p.add_argument("--joint-frictionloss", type=float, default=None,
                   help="Override passive MuJoCo joint frictionloss for all 12 joints")
    p.add_argument("--action-delay-steps", type=int, default=0,
                   help="Delay policy actions by this many 20 ms control steps")
    p.add_argument("--command-vx", type=float, default=0.0,
                   help="v2 commanded ball velocity x in the robot body frame (m/s)")
    p.add_argument("--command-vy", type=float, default=0.0,
                   help="v2 commanded ball velocity y in the robot body frame (m/s)")
    p.add_argument("--command-yaw", type=float, default=0.0,
                   help="v2 commanded base yaw rate in the robot body frame (rad/s)")
    args = p.parse_args()
    if not (args.runs >= 1 and args.duration >= CONTROL_DT and args.seed >= 0 and args.speed >= 0
            and .30 <= args.radius <= 1.0 and args.mass > 0 and args.replay_tail >= 0):
        p.error("Invalid number of runs, seed, duration, perturbation, radius or mass")
    if ((args.joint_damping is not None and args.joint_damping < 0)
            or (args.joint_frictionloss is not None and args.joint_frictionloss < 0)):
        p.error("Joint damping and frictionloss must be nonnegative")
    if not 0 <= args.action_delay_steps <= 10:
        p.error("Action delay must be between 0 and 10 control steps")
    n = round(args.duration / CONTROL_DT)
    if not math.isclose(n * CONTROL_DT, args.duration, abs_tol=1e-8):
        p.error("--duration must be a multiple of 0.02 s")
    if args.case == "push" and not (args.push_force > 0 and args.push_time >= 0
                                    and args.push_duration > 0 and args.push_time + args.push_duration <= args.duration):
        p.error("Use a positive force and duration, with the entire push inside the trial")
    if not (-COMMAND_LIN_LIMIT <= args.command_vx <= COMMAND_LIN_LIMIT
            and -COMMAND_LIN_LIMIT <= args.command_vy <= COMMAND_LIN_LIMIT
            and -COMMAND_YAW_LIMIT <= args.command_yaw <= COMMAND_YAW_LIMIT):
        p.error("v2 commands exceed Isaac training limits")
    out = args.out.resolve()
    policy = None
    if args.policy is not None:
        if args.case == "floor":
            p.error("This policy requires ball observations. Use --case ball or --case push.")
        from policy_io_v2 import Policy
        policy = Policy(args.policy)
        print(f"Checked {policy.checked_samples} Isaac inputs, max actor error {policy.max_sample_error:.3g}")
    command = (args.command_vx, args.command_vy, args.command_yaw)
    scene_path = out / "scene.xml"
    build_scene(scene_path, args.case != "floor", args.radius, args.mass)
    scene = Scene(scene_path, args.case != "floor", args.radius,
                  joint_damping=args.joint_damping,
                  joint_frictionloss=args.joint_frictionloss)
    (out / "initial-state.json").write_text(
        json.dumps(scene.initial_state(), indent=2) + "\n", encoding="utf-8")
    trials = []
    for i in range(args.runs):
        row, trace = scene.run(args.duration, args.seed + i, args.speed,
                               args.push_force if args.case == "push" else 0,
                               args.push_time, args.push_duration, args.replay_tail if i == 0 else 0,
                               policy, command, args.action_delay_steps)
        trials.append(row)
        if i == 0:
            np.savez_compressed(out / "trace.npz", **trace)
        print(f"seed={row['seed']} stand={row['survival_s']:.2f} s "
              f"result={row['reason'] or 'completed'} push={row['push_applied_s']:.3f} s", flush=True)
    source = json.loads((SOURCE.parent / "SOURCE.json").read_text(encoding="utf-8"))
    results = dict(controller="isaac_onnx_v2" if policy is not None else "untrained_fixed_joint_targets",
                   case=args.case, mujoco=mj.__version__,
                   go2_asset_commit=source["commit"], n=args.runs, successes=sum(t["success"] for t in trials),
                   horizon_s=args.duration, mean_survival_s=float(np.mean([t["survival_s"] for t in trials])),
                   physics_dt_s=SIM_DT, trace_dt_s=CONTROL_DT, ball_radius_m=args.radius if scene.on_ball else None,
                   ball_mass_kg=args.mass if scene.on_ball else None, ball_model="free rigid sphere" if scene.on_ball else None,
                   initial_base_speed_bound_m_s=args.speed,
                   joint_passive_damping=scene.joint_damping,
                   joint_passive_frictionloss=scene.joint_frictionloss,
                   action_delay_steps=args.action_delay_steps,
                   command_body_frame=dict(vx_m_s=args.command_vx, vy_m_s=args.command_vy,
                                           yaw_rate_rad_s=args.command_yaw),
                   fixed_joint_targets_rad=scene.targets.tolist() if policy is None else None,
                   joint_order=scene.joint_names,
                   push=dict(force_n=args.push_force, time_s=args.push_time, duration_s=args.push_duration,
                             actual_full_pushes=sum(t["push_applied_s"] >= args.push_duration - SIM_DT/2 for t in trials))
                   if args.case == "push" else None, trials=trials)
    if policy is not None:
        results.update(policy_sha256=policy.sha256, checked_isaac_samples=policy.checked_samples,
                       maximum_onnx_sample_error=policy.max_sample_error)
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"{results['successes']}/{results['n']} | mean {results['mean_survival_s']:.2f} s")


if __name__ == "__main__":
    main()

