"""Unit tests for separating sustained stepping from standing, hopping, sliding and falling."""
import unittest
import numpy as np
from validate_walk import analyze


def synthetic():
    times=np.arange(501)*.02
    seq=np.arange(len(times))%25
    fr=(seq>=4)&(seq<10)
    fl=(seq>=16)&(seq<22)
    flight=np.stack([fr,fl,fl,fr],axis=1)
    xyz=np.zeros((len(times),3))
    xyz[:,0]=.04*times
    vel=np.zeros_like(xyz)
    vel[:,0]=.04
    return dict(times=times,foot_contact=~flight,foot_gap_m=flight*.008,
                ball_xyz=xyz,base_xyz=xyz.copy(),ball_velocity_body=vel)


class TestWalk(unittest.TestCase):
    def test_forward_trot(self):
        r=analyze(synthetic(),True,.04)
        self.assertTrue(r['walk_pass'])
        self.assertEqual(list(r['landings_by_leg'].values()),[20]*4)

    def test_slide(self):
        t=synthetic()
        t['foot_contact'][:]=True
        t['foot_gap_m'][:]=0
        self.assertFalse(analyze(t,True,.04)['walk_pass'])

    def test_stationary(self):
        t=synthetic()
        for key in ['base_xyz','ball_xyz','ball_velocity_body']:
            t[key][:]=0
        self.assertFalse(analyze(t,True,.04)['walk_pass'])

    def test_hop(self):
        t=synthetic()
        for key in ['foot_contact','foot_gap_m']:
            t[key][:]=t[key][:,:1]
        self.assertFalse(analyze(t,True,.04)['walk_pass'])

    def test_no_follow(self):
        t=synthetic()
        t['base_xyz'][:]=0
        self.assertFalse(analyze(t,True,.04)['walk_pass'])

    def test_fall(self):
        self.assertFalse(analyze(synthetic(),False,.04)['walk_pass'])

    def test_clearance(self):
        t=synthetic()
        t["foot_gap_m"]*=.3
        self.assertFalse(analyze(t,True,.04)['walk_pass'])

    def test_brief_contact_dropouts(self):
        t=synthetic()
        t["foot_contact"][:]=True
        t["foot_contact"][::4]=False
        self.assertFalse(analyze(t,True,.04)['walk_pass'])


if __name__=="__main__":
    unittest.main()
