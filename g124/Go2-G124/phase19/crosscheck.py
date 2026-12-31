"""Shared minute and segment grading."""
from gait_audit import legacy
import numpy as np
WINDOW = 750
HORIZON = 3000
FIELDS = ('times', 'base_xyz', 'ball_xyz', 'tilt_deg', 'force_n', 'radial_m', 'ball_velocity_body')


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def rescore(a, success):
    """Mirror the common minute tests and the four independent 15 s windows."""
    steps = len(a['times']) - 1
    require(0 < steps <= HORIZON, 'Unexpected trace length')
    complete = success and steps == HORIZON
    r = legacy.score(a, bool(complete), .04)
    loaded = a['force_n'] > 1.
    loaded[0] = False
    _, original, _ = legacy._events(loaded, a['radial_m'], False)
    walk = legacy._walking(a, bool(complete), .04, original)
    gate = r['stage0_checks']
    stage = complete and r['exchanges'] >= 16 and all(gate[k] for k in ('tilt_ok','no_hop','stable_support'))
    wins = []
    for start in range(0, steps - WINDOW + 1, WINDOW):
        part = {k: a[k][start:start + WINDOW + 1] for k in FIELDS}
        good = (start + WINDOW < steps) or complete
        w = legacy.score(part, bool(good), .04, continuing=start > 0)
        wins.append([int(w['walk_pass'] and w['stage0_pass']), int(w['exchanges'])])
    minute = bool(walk['walk_pass'] and stage)
    return dict(success=bool(complete), survival_s=round(steps * .02, 3),
                exchanges=int(r['exchanges']), walk_pass=bool(walk['walk_pass']),
                stage0_pass=bool(stage), minute=minute, windows=wins,
                strict=minute and len(wins) == 4 and all(bool(w[0]) for w in wins),
                full_dx=float(a['ball_xyz'][-1, 0] - a['ball_xyz'][0, 0]),
                full_body_dx=float(a['base_xyz'][-1, 0] - a['base_xyz'][0, 0]))


