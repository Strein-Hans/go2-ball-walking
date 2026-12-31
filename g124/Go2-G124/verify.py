"""Recompute all paired decisions from archived metrics and rescore the included raw trajectories."""
import sys,tempfile,json,hashlib
from pathlib import Path
from run import verify
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'phase20'))
from pair_report import report,read
from grade import decode,grade
import numpy as np
import rollout
from gait_audit import audit

def main():
    verify()
    ev=root/'evidence'
    model=root/'model'/'walk.onnx'
    print('Policy parity',rollout.check(model,ev/'checks.npz'))
    with tempfile.TemporaryDirectory() as temp:
        for tag in ('split','wide'):
            d=ev/tag
            result=report(d,ev/'mujoco-linux.json',model,Path(temp)/tag,ev/'mujoco-windows.json')
            assert result==read(d/'summary.json')
            r=read(d/'metrics.json')[0]
            assert r['seed']==826000 and r['block']==0
            with np.load(d/'s826000_b0.npz',allow_pickle=False) as z:
                frames=z['frames']
                assert r['trajectory_hash']==hashlib.sha256(frames.tobytes()).hexdigest()
                actual=grade(*decode(frames))
                assert all(actual[k]==r[k] for k in ('strict','wins','whole','ex','ok'))
                assert abs(actual['dx']-r['dx'])<1.e-6
    with np.load(ev/'mujoco-826000.npz',allow_pickle=False) as z:
        tr={k:z[k] for k in z.files}
    ref=read(ev/'mujoco-windows.json')['trials'][0]
    assert ref['pose_sha256']==hashlib.sha256(tr['qpos'].tobytes()).hexdigest()
    out=grade(tr,True)
    geo=audit(tr,expected_s=60)
    assert out['strict'] and out['wins']==ref['windows'] and geo['pass'] and geo['whole']['exchanges']==ref['geom_ex']
    print('PASS: all paired counts reproduced, saved traces verified. No simulator rollouts performed by this check.')
if __name__=='__main__':main()
