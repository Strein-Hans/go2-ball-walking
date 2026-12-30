import mujoco as mj
import numpy as np
from pathlib import Path
import hashlib
import onnxruntime as ort
import phase6_score as p6
from phase9_mj import Probe, BALL, DIRECTIONS, T, ev
from isaac.ball_contract_v2 import ACTION_SCALE, HOME, JOINT_NAMES, COMMAND_LIN_LIMIT

DEFAULT_SCENE = Path(__file__).resolve().with_name("scene.xml")

class RecurrentONNX:
    """ONNX I/O by position, with strict single-row float32 tensor checks."""
    def __init__(self, path):
        blob = Path(path).read_bytes()
        self.sha256 = hashlib.sha256(blob).hexdigest()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(blob, opts, providers=["CPUExecutionProvider"])
        ins, outs = self.session.get_inputs(), self.session.get_outputs()
        if len(ins) not in (1,2) or len(outs) != len(ins):
            raise ValueError("Expected obs -> action or (obs, memory) -> (action, next memory)")
        self.recurrent = len(ins) == 2
        dims = (57,3,12,3) if self.recurrent else (57,12)
        for node, dim in zip(ins + outs, dims):
            if (node.type != "tensor(float)" or len(node.shape) != 2 or node.shape[1] != dim
                    or (isinstance(node.shape[0], int) and node.shape[0] != 1)):
                raise ValueError(f"{node.name} must accept a [1,{dim}] float32 tensor, got {node.shape} {node.type}")
        self.inputs = [x.name for x in ins]
        self.outputs = [x.name for x in outs]
        self.reset()

    def reset(self):
        if self.recurrent:
            self.memory = np.zeros(3, dtype=np.float32)

    def predict(self, obs):
        feeds = {self.inputs[0]: np.asarray(obs, dtype=np.float32)[None,:]}
        if self.recurrent:
            feeds[self.inputs[1]] = self.memory[None,:]
        outputs = self.session.run(self.outputs, feeds)
        a = outputs[0]
        if a.shape != (1,12) or not np.isfinite(a).all():
            raise ValueError("Invalid actor output")
        if self.recurrent:
            state = outputs[1]
            if state.shape != (1,3) or not np.isfinite(state).all():
                raise ValueError("Invalid next memory")
            self.memory = state[0].copy()
        return a[0]


class Tap:
    def __init__(self, controller):
        self.p = controller
        self.obs, self.actions, self.memory = [], [], []
        if callable(getattr(controller, "reset", None)):
            controller.reset()
        self.capture_memory = hasattr(controller, "memory")
        if self.capture_memory:
            self._record_state()
            np.testing.assert_array_equal(self.memory[0], np.zeros(3))

    def _record_state(self):
        state = np.asarray(self.p.memory, dtype=np.float32).reshape(3)
        if not np.isfinite(state).all():
            raise ValueError("Non-finite memory")
        self.memory.append(state.copy())

    def predict(self, obs):
        self.obs.append(obs.copy())
        raw = np.asarray(self.p.predict(obs))
        if raw.shape != (12,) or not np.isfinite(raw).all():
            raise ValueError("Expected 12 finite pre-clip actions")
        self.actions.append(raw.copy())
        if self.capture_memory:
            self._record_state()
        return raw

    @staticmethod
    def commands(applied):
        # validate_v2.Scene.run clips the raw vector once before calling us.
        return np.asarray(HOME) + ACTION_SCALE * applied


def _validate(seed, cmd, direction, duration):
    if seed < 0 or direction not in DIRECTIONS or not 0 <= cmd <= COMMAND_LIN_LIMIT:
        raise ValueError("Invalid seed, direction or forward command")
    if not 0 < duration <= 60 or abs(duration / p6.DT - round(duration / p6.DT)) > 1e-8:
        raise ValueError("Duration must be a positive multiple of 0.02 s, up to 60 s")


def _score(tr, success, cmd, duration):
    stats = p6.score(tr, success, cmd)
    if duration == 15.:
        return stats
    # Keep the original scorer's landings, disjoint exchanges and support
    # rules. Its built-in walk check hard-codes a 750-tick completion flag.
    # Re-evaluate the exact same speed and step tests for the requested span.
    on = tr["force_n"] > 1.
    on[0] = False
    _, original, _ = p6._events(on, tr["radial_m"], False)
    stats.update(p6._walking(tr, success, cmd, original))
    for k in ("stage0_pass", "stage0_checks", "completed_15s", "stand_pass"):
        stats.pop(k)
    return stats


def run_one(controller, seed=41000, cmd=.04, direction="none", duration=15., *, scene=None):
    """Return (metrics, arrays) without writing anything. Supply a Probe or MJCF path.

    A standalone controller can implement just predict(obs_57) -> raw_action_12.
    Only controllers exposing a 3-vector memory are recorded as recurrent.
    """
    _validate(seed, cmd, direction, duration)
    if not isinstance(scene, Probe):
        scene = Probe(DEFAULT_SCENE if scene is None else Path(scene))
    assert scene.joint_names == list(JOINT_NAMES) and scene.start_snapshot["foot_contact_count"] == 4
    np.testing.assert_allclose([scene.m.opt.timestep, scene.joint_damping, scene.joint_frictionloss,
                                scene.radius, ev.CONTROL_DT], [.002,2.,.2,.5,.02])
    tap = Tap(controller)
    scene.forces, scene._samples, scene.velocity = [], [], []
    scene.direction, scene.delta = direction, None
    rec, tr = scene.run(duration, seed, .025 if seed else 0., policy=tap, command=(cmd, 0., 0.))
    tr["foot_contact"], tr["foot_gap_m"] = map(np.array, zip(*scene._samples[1:]))
    tr["force_n"] = np.asarray(scene.forces[1:])
    tr["radial_m"] = tr["foot_gap_m"] + scene.radius + scene.m.geom_size[scene.foot,0]
    tr["qvel"] = np.asarray(scene.velocity[1:])
    tr["obs"], tr["actions"] = np.asarray(tap.obs), np.asarray(tap.actions)
    del scene._samples, scene.forces, scene.velocity
    n = len(tap.obs)
    if tap.capture_memory:
        state = np.asarray(tap.memory)
        assert state.shape == (n+1, 3)
        tr["memory"], tr["next_memory"] = state[:-1], state[1:]
    assert n <= round(duration/p6.DT) and (not rec["success"] or n == round(duration/p6.DT))
    assert all(np.isfinite(a).all() for a in tr.values())
    assert (scene.delta is not None) == (n >= T)
    np.testing.assert_allclose(tr["obs"][:,42:45], tr["base_velocity_body"][:-1], atol=1e-6, rtol=0.)
    np.testing.assert_allclose(tr["obs"][:,48:51], tr["ball_velocity_body"][:-1], atol=1e-6, rtol=0.)
    np.testing.assert_allclose(tr["obs"][1:,30:42], tr["actions"][:-1].clip(-1,1), atol=1e-6, rtol=0.)
    np.testing.assert_array_equal(tr["foot_contact"].sum(1), tr["feet_on_support"])
    expected = np.zeros(57, dtype=np.float32)
    expected[5], expected[54] = -1., 2*cmd
    expected[42:44] = np.random.default_rng(seed).uniform(-.025,.025,2) if seed else 0.
    np.testing.assert_allclose(tr["obs"][0],expected,atol=1.e-6,rtol=0.)
    stats = _score(tr,rec["success"],cmd,duration)
    assert stats["survival_s"] == rec["survival_s"]
    rec.update(stats)
    offset = np.linalg.norm(tr["base_xyz"][:,:2]-tr["ball_xyz"][:,:2],axis=1)
    rec.update(steps=n,cmd=cmd,direction=direction,horizon_s=duration,
               static_initial=seed==0,zero_command=cmd==0.,completed_horizon=rec["success"],
               peak_offset_cm=float(offset.max()*100),
               all_ball_dx_m=float(tr["ball_xyz"][-1,0]-tr["ball_xyz"][0,0]),
               all_base_dx_m=float(tr["base_xyz"][-1,0]-tr["base_xyz"][0,0]),
               all_ball_dy_m=float(tr["ball_xyz"][-1,1]-tr["ball_xyz"][0,1]),
               pulse_target="ball" if direction in BALL else ("none" if direction=="none" else "base"),
               measured_delta_world_m_s=None if scene.delta is None else scene.delta.tolist(),
               memory_recorded=tap.capture_memory)
    return rec,tr
