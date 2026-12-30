import mujoco as mj
import numpy as np
from policy_io_v2 import body_velocity
import phase8_mj as p8

ev = p8.ev


T = p8.TICK


BALL = {"byp": (0., .03), "bym": (0., -.03)}


DIRECTIONS = {**p8.DIRECTIONS, **BALL}


class Probe(p8.Probe):
    def sample(self):
        if not hasattr(self, "velocity") or self.direction not in BALL:
            return super().sample()
        if len(self.velocity) == T + 1:
            m, d = self.m, self.d
            assert abs(d.time - 2.) < 1.e-10
            joint = m.body_jntadr[self.ball]
            assert m.jnt_type[joint] == mj.mjtJoint.mjJNT_FREE
            start = m.jnt_dofadr[joint]
            self.before = d.qvel.copy()
            pose, ctrl = d.qpos.copy(), d.ctrl.copy()
            before = body_velocity(m, d, self.ball)
            delta = np.zeros_like(d.qvel)
            delta[start:start+2] = BALL[self.direction]
            d.qvel[start:start+2] += delta[start:start+2]
            mj.mj_forward(m, d)
            after = body_velocity(m, d, self.ball)
            self.delta = after[3:] - before[3:]
            np.testing.assert_array_equal(d.qpos, pose)
            np.testing.assert_array_equal(d.ctrl, ctrl)
            np.testing.assert_array_equal(d.qvel, self.before + delta)
            np.testing.assert_allclose(after[:3], before[:3], atol=1e-12, rtol=0.)
            np.testing.assert_allclose(self.delta, [*BALL[self.direction], 0.], atol=1e-12, rtol=0.)
        self.velocity.append(self.d.qvel.copy())
        return ev.Recorder.sample(self)
