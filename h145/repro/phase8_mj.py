import mujoco as mj
import numpy as np
from policy_io_v2 import body_velocity
import phase7_eval_mj as ev

DIRECTIONS = {"none": (0., 0.), "xp": (.05, 0.), "xm": (-.05, 0.), "yp": (0., .05), "ym": (0., -.05)}


TICK = 100


class Probe(ev.Recorder):
    def sample(self):
        if hasattr(self, "velocity"):
            d, m = self.d, self.m
            # Scene.run takes one initial sample outside the capture loop.
            if len(self.velocity) == TICK + 1:
                assert abs(d.time - 2.) < 1.e-10
                assert int(m.jnt_dofadr[m.body_jntadr[self.base]]) == 0
                assert m.jnt_type[m.body_jntadr[self.base]] == mj.mjtJoint.mjJNT_FREE
                self.before = d.qvel.copy()
                pose, ctrl = d.qpos.copy(), d.ctrl.copy()
                v0 = body_velocity(m, d, self.base)
                if self.direction != "none":
                    d.qvel[:2] += DIRECTIONS[self.direction]
                    mj.mj_forward(m, d)
                v1 = body_velocity(m, d, self.base)
                np.testing.assert_array_equal(pose, d.qpos)
                np.testing.assert_array_equal(ctrl, d.ctrl)
                np.testing.assert_array_equal(self.before[2:], d.qvel[2:])
                self.delta = v1[3:] - v0[3:]
                np.testing.assert_allclose(self.delta, [*DIRECTIONS[self.direction], 0.], atol=1e-12, rtol=0.)
                np.testing.assert_allclose(v1[:3], v0[:3], atol=1e-12, rtol=0.)
            self.velocity.append(d.qvel.copy())
        return super().sample()
