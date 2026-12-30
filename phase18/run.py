"""Recompute one continuous minute from the frozen Phase 18 E1 controller on CPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
import mujoco as mj
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
ENGINE = HERE / 'engine'
if not ENGINE.is_dir():
    ENGINE = HERE.parent / 'h145' / 'repro'
if not (ENGINE / 'scene.xml').is_file():
    raise SystemExit('Missing scene. Unpack the full GitHub archive, including h145/repro, or use the standalone bundle.')
sys.path[:0] = [str(HERE), str(ENGINE)]
from isaac.ball_contract_v2 import HOME, ACTION_SCALE, JOINT_NAMES
from phase7_eval_mj import Recorder
import phase6_score as scorer

SHA = '68851f37276a9643199c521d6fb8dfdb0941ac15395c43cc42a886467b908ed5'
MODEL = HERE / 'rescue.onnx'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, values):
    def convert(x):
        return x.item() if isinstance(x, np.generic) else x.tolist()
    path.write_text(json.dumps(values, indent=2, allow_nan=False, default=convert), encoding='utf8')


class Actor:
    def __init__(self):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(MODEL.read_bytes(), opts, providers=['CPUExecutionProvider'])
        self.inputs = self.session.get_inputs()
        signature = self.inputs + self.session.get_outputs()
        assert [node.shape for node in signature] == [[1, 57], [1, 7], [1, 12], [1, 7]]
        assert all(node.type == 'tensor(float)' for node in signature)
        self.reset()

    def reset(self):
        self.states = [np.zeros(7, np.float32)]
        self.obs, self.actions = [], []

    def forward(self, obs, state):
        feeds = {k.name: v[None, :] for k, v in zip(self.inputs, (obs, state))}
        a, h = self.session.run(None, feeds)
        return a[0], h[0]

    def predict(self, obs):
        a, h = self.forward(obs, self.states[-1])
        if not np.isfinite(a).all() or not np.isfinite(h).all():
            raise ValueError('Nonfinite network output')
        self.states.append(h)
        self.obs.append(obs)
        self.actions.append(a)
        return a

    @staticmethod
    def commands(applied):
        return np.asarray(HOME) + ACTION_SCALE * applied


def verify():
    if not __debug__:
        raise RuntimeError('Run without -O. Assertions are part of the acceptance test.')
    assert digest(MODEL) == SHA, 'Phase 18 E1 checksum mismatch'
    manifest = (HERE / 'SHA256SUMS').read_text(encoding='utf8').splitlines()
    for line in manifest:
        expected, name = line.split('  ', 1)
        path = ENGINE / name[7:] if name.startswith('engine/') else HERE / name
        if not path.is_file() or digest(path) != expected:
            raise ValueError('Missing or modified input: ' + name)
    actor = Actor()
    errors = {}
    with np.load(HERE / 'checks.npz', allow_pickle=False) as z:
        for kind in ('samples', 'active'):
            x = z[kind]
            y = np.stack([np.concatenate(actor.forward(r[:57], r[57:64])) for r in x])
            err = np.abs(y - x[:, 64:])
            assert np.isfinite(err).all() and err.max() <= 1e-4, 'Policy output check failed'
            errors[kind] = dict(rows=len(x), action_max=float(err[:, :12].max()),
                                memory_max=float(err[:, 12:].max()))
    scene = Recorder(ENGINE / 'scene.xml')
    assert scene.joint_names == list(JOINT_NAMES) and scene.start_snapshot['foot_contact_count'] == 4
    assert scene.m.neq == 0 and scene.m.nv == 24
    for body in [scene.ball, scene.base]:
        assert scene.m.jnt_type[scene.m.body_jntadr[body]] == mj.mjtJoint.mjJNT_FREE
    np.testing.assert_allclose([scene.m.opt.timestep, scene.joint_damping, scene.joint_frictionloss,
                                scene.m.geom_size[scene.sphere, 0], scene.m.body_mass[scene.ball]],
                               [.002, 2., .2, .5, 1.5])
    print('Verified', len(manifest), 'files and network outputs.', flush=True)
    return actor, scene, errors


def simulate(actor, scene, seed, seconds=60, push=0, onset=5):
    actor.reset()
    scene._samples, scene.forces = [], []
    r, tr = scene.run(seconds, seed, .025, push_force=push, push_time=onset, push_duration=.12,
                      policy=actor, command=(.04, 0., 0.))
    tr.update(obs=np.asarray(actor.obs), actions=np.asarray(actor.actions),
              memory=np.asarray(actor.states), force_n=np.asarray(scene.forces[1:]))
    tr['foot_contact'], gap = map(np.asarray, zip(*scene._samples[1:]))
    tr['radial_m'] = gap + scene.radius + scene.m.geom_size[scene.foot, 0]
    assert all(np.isfinite(x).all() for x in tr.values())
    n = len(tr['times'])
    assert n == len(tr['actions']) + 1 and tr['memory'].shape == (n, 7)
    np.testing.assert_allclose(tr['times'], np.arange(n) * .02, rtol=0., atol=1e-7)
    np.testing.assert_array_equal(tr['memory'][0], np.zeros(7))
    np.testing.assert_array_equal(tr['foot_contact'].sum(1), tr['feet_on_support'])
    np.testing.assert_allclose(tr['obs'][1:, 30:42], tr['actions'][:-1].clip(-1, 1), atol=1e-6, rtol=0.)
    np.testing.assert_allclose(tr['obs'][:, 42:45], tr['base_velocity_body'][:-1], atol=1e-6, rtol=0.)
    np.testing.assert_allclose(tr['obs'][:, 48:51], tr['ball_velocity_body'][:-1], atol=1e-6, rtol=0.)
    ref = np.zeros(57)
    ref[5], ref[54] = -1., .08
    ref[42:44] = np.random.default_rng(seed).uniform(-.025, .025, 2)
    np.testing.assert_allclose(tr['obs'][0], ref, atol=1e-6, rtol=0.)
    return r, tr


def assess(r, tr):
    """Grade the unbroken minute and separately score 4 contiguous windows."""
    finished = r['success'] and len(tr['times']) == 3001 and r['survival_s'] == 60.
    stats = scorer.score(tr, r['success'], .04)
    loaded = tr['force_n'] > 1.
    loaded[0] = False
    _, events, _ = scorer._events(loaded, tr['radial_m'], False)
    walking = scorer._walking(tr, finished, .04, events)
    guard = dict(completed_60s=finished, sixteen_exchanges=stats['exchanges'] >= 16,
                 tilt_ok=stats['peak_tilt_deg'] <= 20, no_hop=stats['max_no_support_s'] < .06,
                 stable_support=stats['max_low_support_s'] < .1)
    windows = []
    for start in range(0, 3000, 750):
        if start + 750 >= len(tr['times']):
            break
        piece = {k: tr[k][start:start + 751] for k in
                 ('times', 'base_xyz', 'ball_xyz', 'ball_velocity_body', 'tilt_deg', 'radial_m', 'force_n')}
        w = scorer.score(piece, start + 750 < len(tr['times']) - 1 or finished, .04, continuing=start > 0)
        windows.append(dict(start_s=start // 50, exchanges=w['exchanges'],
                            passed=w['walk_pass'] and w['stage0_pass'],
                            checks={**w['walk_checks'], **w['stage0_checks']}))
    assert r['push_applied_s'] == 0
    r.update(walking)
    r.update(guard=guard, minute_pass=bool(walking['walk_pass'] and all(guard.values())),
             windows=windows, all_windows_pass=len(windows) == 4 and all(w['passed'] for w in windows),
             ball_dx_m=float(tr['ball_xyz'][-1, 0] - tr['ball_xyz'][0, 0]),
             base_dx_m=float(tr['base_xyz'][-1, 0] - tr['base_xyz'][0, 0]),
             exchanges=stats['exchanges'], exchange_ticks=stats['exchange_ticks'],
             frames=len(tr['times']), physics_steps=len(tr['actions']) * 10, model_sha256=SHA)
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=205000)
    parser.add_argument('--out', type=Path, help='New directory. Default: runs/<seed>-<timestamp>')
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--no-html', action='store_true')
    args = parser.parse_args()
    if args.seed < 0:
        parser.error('Use a nonnegative seed')
    actor, scene, errors = verify()
    if args.verify:
        return
    out = args.out or HERE / 'runs' / f'{args.seed}-{time.time_ns()}'
    out.mkdir(parents=True, exist_ok=False)
    print('Computing 60 s in MuJoCo on CPU, seed', args.seed, flush=True)
    r, tr = simulate(actor, scene, args.seed)
    r = assess(r, tr)
    r.update(parity=errors, versions=dict(python=platform.python_version(), numpy=np.__version__,
                                         mujoco=mj.__version__, onnxruntime=ort.__version__, os=platform.system()))
    write_json(out / 'result.json', r)
    np.savez_compressed(out / 'trajectory.npz', **tr)
    if not args.no_html:
        from replay import write_replay
        write_replay(ENGINE, tr, r, out / 'replay.html')
    print('Output:', out)
    print('Survival %.2f s | ball %.4f m | body %.4f m | exchanges %d | all windows %s' %
          (r['survival_s'], r['ball_dx_m'], r['base_dx_m'], r['exchanges'], r['all_windows_pass']))
    if not r['minute_pass']:
        raise SystemExit('FAIL: minute acceptance conditions were not met. Inspect result.json.')
    print('GO2_MINUTE_PASS')


if __name__ == '__main__':
    main()
