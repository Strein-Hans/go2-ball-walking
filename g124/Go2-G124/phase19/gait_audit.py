"""Independent geometric checks on a recorded Go2 trajectory. No mj_step.

Run on an NPZ or a directory of NPZ files, for example:
  python gait_audit.py ../minute --out gait.json
Use 50 Hz samples in FR, FL, RR, RL order. A complete time window is
required. For a fall at an exact window boundary specify --expected-s.
The additional limits below are project diagnostics, not validated safety
limits. Surface slip is a finite-interval estimate, not peak contact speed.
"""
from pathlib import Path
import argparse
import importlib.util
import json
import math

import mujoco as mj
import numpy as np

ENGINE = Path(__file__).resolve().parents[1] / 'mj'
LEGS = ('FR', 'FL', 'RR', 'RL')
DT = .02


def _module(name):
    spec = importlib.util.spec_from_file_location('_audit_' + name, ENGINE / (name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


legacy = _module('phase6_score')


def load_model(scene=None):
    return _module('mjcf_io').load_scene(Path(scene) if scene else ENGINE / 'scene.xml')


def _geometry(model, qpos):
    """Get *actual* spherical foot centres including the MJCF geom offsets."""
    feet = [model.geom('balance_foot_' + name).id for name in LEGS]
    sphere = model.geom('balance_sphere').id
    gids = np.array(feet + [sphere])
    if np.any(model.geom_type[gids] != mj.mjtGeom.mjGEOM_SPHERE):
        raise ValueError('This audit requires spherical feet and a sphere')
    body = model.geom_bodyid[gids]
    if model.jnt_type[model.body_jntadr[body[-1]]] != mj.mjtJoint.mjJNT_FREE:
        raise ValueError('Free ball required')
    radii = model.geom_size[gids, 0]
    data = mj.MjData(model)
    n = len(qpos)
    centre = np.empty((n, len(body), 3))
    axes = np.empty((n, len(body), 3, 3))
    base = np.empty((n, 3))
    up = np.empty(n)
    base_id = model.body('base').id
    for i, q in enumerate(qpos):
        data.qpos[:] = q
        mj.mj_kinematics(model, data)
        centre[i] = data.xpos[body]
        axes[i] = data.xmat[body].reshape(-1, 3, 3)
        base[i] = data.xpos[base_id]
        up[i] = data.xmat[base_id, 8]
    centre += np.einsum('tgij,gj->tgi', axes, model.geom_pos[gids])
    tilt = np.rad2deg(np.arccos(np.clip(up, -1., 1.)))
    return centre, axes, base, radii, tilt


def _slip(centre, axes, radii, normal):
    """Transport both material points at the old contact normal through one step.

    For the lower ball point, the no-slip centre increment equals the
    negative XY movement induced by rotation of the bottom radius vector.
    For feet, subtract the two material increments, then remove the normal
    component. Using the foot *centre* alone would count rolling as sliding.
    """
    rotation = axes[1:] @ axes[:-1].swapaxes(-1, -2) - np.eye(3)
    move = np.diff(centre, axis=0)
    ball_delta = move[:, -1, :2]
    roll_delta = radii[-1] * rotation[:, -1, :2, 2]
    ground_error = np.linalg.norm(ball_delta - roll_delta, axis=1)
    axis = normal[:-1]
    foot_delta = move[:, :4] - radii[None, :4, None] * np.einsum(
        'tfij,tfj->tfi', rotation[:, :4], axis)
    upper = move[:, 4:] + radii[-1] * np.einsum('tij,tfj->tfi', rotation[:, 4], axis)
    error = foot_delta - upper
    residual = error - (error * axis).sum(-1, keepdims=True) * axis
    return roll_delta, ground_error, np.linalg.norm(residual, axis=-1)


def _events(on, touching, radial, gap, normal, axes, radius):
    """Preserve the original 5 mm rise and stable loading rules; add separation
    and a distinct landing location on the *rotating* surface.
    """
    candidates, _, _ = legacy._events(on, radial, False)
    material = np.einsum('tij,tfi->tfj', axes[:, 4], normal)
    support = on.sum(1)
    kept, logs = [], []
    for hi, leg, lo, rise in candidates:
        j = LEGS.index(leg)
        free = (~touching[lo:hi, j]) & (gap[lo:hi, j] >= .003)
        clear = bool(np.any(free[:-1] & free[1:]))
        # Angle between the two nearest points on the ball, in its own frame.
        dot = np.clip(material[lo - 1, j] @ material[hi, j], -1., 1.)
        arc = float(radius * np.arccos(dot))
        if not clear or arc < .005 or not (support[lo:hi] > 0).all():
            continue
        kept.append((hi, leg, lo, rise))
        logs.append(dict(leg=leg, lift_tick=int(lo), land_tick=int(hi),
                         confirm_tick=int(hi + 2), peak_gap_mm=round(float(gap[lo:hi, j].max() * 1e3), 4),
                         replant_mm=round(arc * 1e3, 4), rise_mm=round(float(rise * 1e3), 4)))
    _, pairs = legacy._exchanges(kept, support)
    _, old_pairs = legacy._exchanges(candidates, support)
    return logs, [int(b + 2) for a, b in pairs], [int(b + 2) for a, b in old_pairs]


def _num(x):
    return round(float(x), 6) if np.isfinite(x) else None


def audit(trace, model=None, segment_s=15, target_speed=.04, *, expected_s=None):
    """JSON-ready, per-window contact audit of one 50 Hz MuJoCo trace.

    Required trace fields: times, qpos, force_n. Optional cross-checks:
    radial_m, foot_contact, base_xyz, ball_xyz, tilt_deg, feet_on_floor,
    body_on_floor. Supply a matching model for non-default MJCF parameters.
    For early termination detection set expected_s to the planned horizon.
    """
    if model is None:
        model = load_model()
    t = np.asarray(trace['times'], dtype=float)
    n = len(t)
    if (n < 2 or t.ndim != 1 or not np.isfinite(t).all() or
            not np.allclose(t - t[0], np.arange(n) * DT, rtol=0, atol=2e-6)):
        raise ValueError('Expected uninterrupted 50 Hz samples including initial pose')
    width = round(segment_s / DT)
    if width < 50 or abs(width * DT - segment_s) > 1e-6 or not 0 < target_speed < np.inf:
        raise ValueError('Choose windows of at least one second and a positive speed')
    if expected_s is not None and not 0 < expected_s < np.inf:
        raise ValueError('Expected duration must be positive and finite')

    def read(key, shape):
        x = np.asarray(trace[key])
        if x.shape != shape or not np.isfinite(x).all():
            raise ValueError('Invalid ' + key + ', expected ' + str(shape))
        return x

    qpos = read('qpos', (n, model.nq))
    forces = read('force_n', (n, 4))
    if (forces < 0).any():
        raise ValueError('Expected nonnegative foot-to-ball normal forces')
    centre, axes, base, radii, tilt = _geometry(model, qpos)
    ball = centre[:, 4]
    v = centre[:, :4] - ball[:, None]
    radial = np.linalg.norm(v, axis=-1)
    if radial.min() <= 0:
        raise ValueError('Invalid sphere geometry')
    normal = v / radial[..., None]
    gap = radial - radii[-1] - radii[:4]
    for key, actual in [('base_xyz', base), ('ball_xyz', ball), ('radial_m', radial), ('tilt_deg', tilt)]:
        if key in trace:
            observed = read(key, actual.shape)
            if not np.allclose(actual, observed, rtol=2e-5, atol=1e-4 if key == 'tilt_deg' else 2e-6):
                raise ValueError('Inconsistent pose or scene for ' + key)
    on = forces > 1.
    on[0] = False
    touching = read('foot_contact', (n, 4)).astype(bool) if 'foot_contact' in trace else forces > 0.
    if (on & ~touching).any():
        raise ValueError('Loaded foot without contact')
    floor = np.zeros(n, dtype=bool)
    for key in ('feet_on_floor', 'body_on_floor'):
        if key in trace:
            floor |= read(key, (n,)).astype(bool)
    events, confirmed, old = _events(on, touching, radial, gap, normal, axes, radii[-1])
    roll, residual, slip = _slip(centre, axes, radii, normal)
    loaded = on[1:] & on[:-1]
    path = np.linalg.norm(np.diff(ball[:, :2], axis=0), axis=1)
    offset = np.linalg.norm(base[:, :2] - ball[:, :2], axis=1)

    def window(start, end):
        span = (end - start) * DT
        ticks = slice(start, end)
        samples = slice(start, end + 1)
        dx, dy = ball[end, :2] - ball[start, :2]
        body_dx = base[end, 0] - base[start, 0]
        track = path[ticks].sum()
        rolled = roll[ticks, 0].sum()
        ground_error = residual[ticks].sum()
        ratio = ground_error / track if track > 1e-8 else np.inf
        stance = slip[ticks][loaded[ticks]] * (1000 / DT)
        mean_slip = stance.mean() if len(stance) else np.inf
        local = [e for e in events if start < e['confirm_tick'] <= end]
        exchanges = [i for i in confirmed if start < i <= end]
        by_leg = {leg: sum(e['leg'] == leg for e in local) for leg in LEGS}
        progress = np.arange(start, end + 1, 50)
        forward = np.diff(ball[progress, 0]) >= target_speed * .5
        consistency = float(forward.mean()) if len(forward) else 0.
        support = on[start + 1:end + 1].sum(1)
        max_air = max((hi - lo for lo, hi in legacy._runs(support == 0)), default=0)
        max_weak = max((hi - lo for lo, hi in legacy._runs(support <= 1)), default=0)
        checks = dict(
            complete_window=span >= segment_s - 1e-8,
            ball_tracks=.6 * target_speed <= dx / span <= 1.4 * target_speed,
            base_follows=.6 * target_speed <= body_dx / span <= 1.4 * target_speed and offset[samples].max() <= .2,
            sustained=consistency >= .6 and abs(dy) <= max(.1, abs(dx) * .35),
            rolling=ratio <= .10 and rolled > 0,
            limited_slip=mean_slip <= 500 * target_speed,
            four_legs=min(by_leg.values()) >= max(2, math.ceil(.35 * span)),
            alternating=len(exchanges) >= max(1, math.ceil(4 * span / 15 - 1e-8)),
            stable=max_air < 3 and max_weak < 5 and tilt[samples].max() <= 20 and not floor[samples].any())
        checks = {k: bool(v) for k, v in checks.items()}

        def median(k):
            return _num(np.median([e[k] for e in local])) if local else None

        return {
            'pass': all(checks.values()), 'checks': checks, 'start_s': _num(start * DT), 'end_s': _num(end * DT),
            'ball_dx_m': _num(dx), 'ball_dy_m': _num(dy), 'base_dx_m': _num(body_dx),
            'roll_dx_m': _num(rolled), 'ball_path_m': _num(track), 'ground_residual_m': _num(ground_error),
            'ground_slip_ratio': _num(ratio), 'stance_slip_mm_s': _num(mean_slip),
            'stance_slip_p95_mm_s': _num(np.percentile(stance, 95)) if len(stance) else None,
            'loaded_intervals': len(stance), 'landings_by_leg': by_leg, 'landings': len(local),
            'median_gap_mm': median('peak_gap_mm'), 'median_replant_mm': median('replant_mm'),
            'exchanges': len(exchanges), 'original_exchanges': sum(start < i <= end for i in old),
            'max_exchange_gap_s': _num(max(np.diff([start, *exchanges, end])) * DT),
            'max_landing_gap_s': _num(max(np.diff([start] + [e['confirm_tick'] for e in local] + [end])) * DT),
            'peak_tilt_deg': _num(tilt[samples].max()), 'peak_offset_mm': _num(offset[samples].max() * 1000),
            'forward_fraction_1s': _num(consistency), 'no_support_s': _num(max_air * DT),
            'weak_support_s': _num(max_weak * DT)}

    segments = [window(i, min(i + width, n - 1)) for i in range(0, n - 1, width)]
    whole = window(0, n - 1)
    duration = (n - 1) * DT
    complete = expected_s is None or abs(expected_s - duration) < 1e-6
    return {'pass': bool(complete and whole['pass'] and all(v['pass'] for v in segments)),
            'duration_s': _num(duration), 'expected_s': expected_s, 'duration_matches': bool(complete),
            'whole': whole, 'segments': segments, 'events': events, 'exchange_confirm_ticks': confirmed,
            'criteria': dict(leg_order=LEGS, sample_hz=50, target_speed_m_s=target_speed, window_s=segment_s,
                             min_loaded_n_exclusive=1, min_rise_mm=5, min_stable_samples=3, min_unloaded_samples=3,
                             min_gap_mm=3, min_consecutive_clear_samples=2, min_replant_mm=5,
                             min_landings_per_leg_hz=.35, min_exchanges_per_15_s=4, max_ground_slip_ratio=.1,
                             max_mean_stance_slip_mm_s=500 * target_speed, min_forward_fraction=.6,
                             measured_contact='foot_contact' in trace,
                             checked_floor='feet_on_floor' in trace and 'body_on_floor' in trace,
                             scope='50 Hz interval estimates. No per-substep slip measurement. '
                                   'Events assigned once at confirmation, including across window boundaries.')}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('--out', type=Path, help='New JSON output, includes individual landing evidence')
    p.add_argument('--segment-s', type=float, default=15.)
    p.add_argument('--expected-s', type=float, default=None)
    p.add_argument('--target-speed', type=float, default=.04)
    p.add_argument('--scene', type=Path, help='Matching scene XML, defaults to the local walking model')
    args = p.parse_args()
    paths = sorted(args.source.glob('*.npz')) if args.source.is_dir() else [args.source]
    if not paths:
        p.error('No NPZ traces found')
    model = load_model(args.scene)
    results = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as tr:
            r = audit(tr, model, args.segment_s, args.target_speed, expected_s=args.expected_s)
        results[path.stem] = r
        print(path.stem, 'PASS' if r['pass'] else 'CHECK', r['duration_s'], 's',
              [s['exchanges'] for s in r['segments']], 'exchanges by window',
              r['whole']['ground_slip_ratio'], 'ground slip ratio',
              r['whole']['stance_slip_mm_s'], 'mm/s mean loaded slip', flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open('x', encoding='utf-8') as out:
            json.dump(results, out, ensure_ascii=False, allow_nan=False, indent=2)
