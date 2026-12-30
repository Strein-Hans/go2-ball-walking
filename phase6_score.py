"""Independent 50 Hz scorer for one 15 s Go2 P6 rollout. NumPy only.

Input column order is FR, FL, RR, RL. Contact is a proxy: Isaac foot net
force or MuJoCo foot-ball normal force > 1 N. Lift is centre-to-foot radial
change since the last stable load, not geometric clearance. The old walking
criteria are reported separately with this same proxy, not used as a reward.
"""
import math
import numpy as np

LEGS = ("FR", "FL", "RR", "RL")
DT = .02
STEPS = 750
LIFT_M = .005


def _runs(mask):
    """Half-open intervals of consecutive true samples."""
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def _first(mask, length):
    """Last tick of the first stable span, or an unreachable tick."""
    for lo, hi in _runs(mask):
        if hi - lo >= length:
            return lo + length - 1
    return len(mask) + 1


def _events(on, radial, continuing):
    """Track P6 events and original-style events before the P6 arming gate."""
    stable = np.zeros_like(on)
    stable[1:] = on[1:] & on[:-1]
    ref = np.maximum.accumulate(np.where(stable, np.arange(len(on))[:, None], 0), axis=0)
    rise = np.where(ref > 0, radial - np.take_along_axis(radial, ref, axis=0), 0.)
    # For in-progress historical excerpts the episode already met the arming
    # condition. A fresh rollout must demonstrate it from post-reset samples.
    armed = max(15, _first(on.sum(axis=1) >= 3, 10)) if not continuing else 3
    qualified = []
    original = []
    for j in range(4):
        loaded = on[:, j]
        start = max(armed, _first(loaded, 5) + 1) if not continuing else 3
        for lo, hi in _runs(~loaded):
            if lo < 3 or hi + 3 > len(on) or hi - lo < 3:
                continue
            if not (loaded[lo-3:lo].all() and loaded[hi:hi+3].all()):
                continue
            height = float(rise[lo:hi, j].max())
            if height < LIFT_M:
                continue
            original.append((hi, j))
            if lo >= start:
                qualified.append((hi, LEGS[j], lo, height))
    return sorted(qualified), sorted(original), rise


def _exchanges(events, support):
    """Greedily consume feet into pairs, then consume opposite pairs once."""
    opposite = {"FR": "RL", "RL": "FR", "FL": "RR", "RR": "FL"}
    pending = {}
    pairs = []
    for tick, leg, lo, _ in events:
        other = opposite[leg]
        if other in pending and tick - pending[other][0] <= 7:
            other_tick, other_start = pending.pop(other)
            pending.pop(leg, None)
            group = "A" if leg in ("FR", "RL") else "B"
            pairs.append((tick, group, other_tick, min(lo, other_start)))
        else:
            pending[leg] = (tick, lo)
    exchanges = []
    previous = None
    for curr in pairs:
        tick, group, _, _ = curr
        if previous is not None and previous[1] != group:
            gap = tick - previous[0]
            if gap < 5:  # Too close, in particular two pairs landing together.
                previous = None
                continue
            # Reference rule uses a cumulative count over this candidate only.
            if gap <= 40 and np.count_nonzero(support[previous[0]:tick+1] <= 1) < 5:
                # Reject staggered landings following simultaneous flight too.
                if (support[previous[3]:tick+1] > 0).all():
                    exchanges.append([previous[0], tick])
                previous = None
                continue
        previous = curr
    return pairs, exchanges


def _walking(trace, success, vx, original):
    """Port of validate_walk.analyze for arrays without MuJoCo dependencies."""
    base, ball = trace["base_xyz"][:, :2], trace["ball_xyz"][:, :2]
    last = len(ball) - 1 if success else max(1, len(ball) - 26)
    start = min(50, last // 3)
    span = (last - start) * DT
    dx, dy = ball[last] - ball[start]
    body_dx, body_dy = base[last] - base[start]
    v = trace["ball_velocity_body"][start:last, 0]
    velocity = float(np.mean(v))
    bins = np.arange(start, last + 1, 50)
    progress = float((np.diff(ball[bins, 0]) >= vx * .5).mean()) if len(bins) > 1 else 0.
    offset = float(np.linalg.norm(base[:last+1] - ball[:last+1], axis=1).max())
    clusters, counts = [], [0] * 4
    for tick, leg in original:
        counts[leg] += 1
        if not clusters or tick - clusters[-1][0] > 2:
            clusters.append((tick, {leg}))
        else:
            clusters[-1][1].add(leg)
    alternating, prev = 0, None
    for tick, legs in clusters:
        if len(legs) > 2:
            prev = None
            continue
        if prev is not None and tick - prev[0] <= 50 and legs.isdisjoint(prev[1]):
            alternating += 1
        prev = (tick, legs)
    checks = dict(
        survived=bool(success),
        ball_tracks=bool(.6*vx <= velocity <= 1.4*vx and .6*vx <= dx/span <= 1.4*vx),
        body_follows=bool(.6*vx <= body_dx/span <= 1.4*vx and offset <= .20),
        sustained=bool(progress >= .6 and abs(dy) <= max(.10, .35*abs(dx))),
        steps=min(counts) >= max(2, math.ceil(.35*span)) and alternating >= max(3, math.ceil(.75*span)),
    )
    return dict(walk_pass=vx > 0 and all(checks.values()), walk_checks=checks,
                window_s=[round(start*DT, 2), round(last*DT, 2)],
                dx_ball_m=round(float(dx), 5), dy_ball_m=round(float(dy), 5),
                dx_base_m=round(float(body_dx), 5), dy_base_m=round(float(body_dy), 5),
                mean_ball_vx_body=round(velocity, 6),
                vx_rmse=round(float(np.sqrt(np.mean((v-vx)**2))), 6),
                max_base_ball_offset_m=round(offset, 5),
                forward_fraction_1s=round(progress, 4), alternating_transitions=alternating,
                walk_landings_by_leg=dict(zip(LEGS, counts)))


def score(trace, success, vx, *, continuing=False, contact_proxy=False):
    """Score one trial without altering its data. True success is the engine flag.

    The default mode expects the common NPZ fields from paired_replay_isaac
    and paired_replay_mj. Only for legacy evidence use contact_proxy=True
    with foot_contact/foot_gap_m, and continuing=True for a clip starting in
    the middle of an already armed episode. Neither is used for P6 trials.
    """
    t = np.asarray(trace["times"], dtype=float)
    n = len(t)
    vx = float(vx)
    if t.ndim != 1 or n < 2 or not np.isfinite(t).all() or not np.allclose(
            t-t[0], np.arange(n)*DT, atol=2e-6, rtol=0):
        raise ValueError("Expected finite 50 Hz frames, including a reset sample")
    if not np.isfinite(vx) or vx < 0:
        raise ValueError("Expected zero or positive forward velocity")
    if not isinstance(success, (bool, np.bool_)):
        raise ValueError("Expected a boolean simulator success flag")
    def read(name, shape):
        a = np.asarray(trace[name], dtype=float)
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"{name} must be finite and have shape {shape}")
        return a

    fields = {k: read(k, (n, 3)) for k in ("ball_xyz", "base_xyz", "ball_velocity_body")}
    tilt = read("tilt_deg", (n,))
    if contact_proxy:
        on = read("foot_contact", (n, 4)).astype(bool)
        radial = read("foot_gap_m", (n, 4))
    else:
        on = read("force_n", (n, 4)) > 1.
        radial = read("radial_m", (n, 4))
        if not continuing:
            on[0] = False  # Initial force samples can be stale.
    support = on.sum(axis=1)
    events, original, rise = _events(on, radial, continuing)
    pairs, exchanges = _exchanges(events, support)
    completed = bool(success and n == STEPS+1)
    peak = float(tilt.max())
    # Skip reset force; report any flight. Three consecutive unweighted
    # samples imply a hop. Five ticks on at most one foot flag poor support.
    post = support[1:]
    flight = _runs(post == 0)
    longest_zero = max((b-a for a, b in flight), default=0)
    longest_weak = max((b-a for a, b in _runs(post <= 1)), default=0)
    checks = dict(completed_15s=completed)
    if vx > 0:
        checks.update(four_exchanges=len(exchanges) >= 4, tilt_ok=peak <= 20.,
                      no_hop=longest_zero < 3, stable_support=longest_weak < 5)
    counts = {leg: sum(e[1] == leg for e in events) for leg in LEGS}
    ball, base = fields["ball_xyz"], fields["base_xyz"]
    result = dict(
        command_vx=vx, success=bool(success), completed_15s=completed,
        survival_s=round((n-1)*DT, 2), frames=n, peak_tilt_deg=peak,
        stage0_pass=all(checks.values()), stage0_checks=checks,
        stand_pass=completed if vx == 0 else None,
        contact_proxy=bool(contact_proxy), continuing=bool(continuing),
        ball_drift_m=float(np.linalg.norm(ball[-1, :2]-ball[0, :2])),
        base_drift_m=float(np.linalg.norm(base[-1, :2]-base[0, :2])),
        max_ball_drift_m=float(np.linalg.norm(ball[:, :2]-ball[0, :2], axis=1).max()),
        max_base_drift_m=float(np.linalg.norm(base[:, :2]-base[0, :2], axis=1).max()),
        max_no_support_s=round(longest_zero * DT, 2),
        max_low_support_s=round(longest_weak * DT, 2),
        unsupported_frames=int((post == 0).sum()), hop_count=sum(b-a>=3 for a,b in flight),
        support_fraction_by_leg=dict(zip(LEGS, on[1:].mean(axis=0).tolist())),
        max_rise_mm_by_leg=dict(zip(LEGS, (1000*rise.max(axis=0)).round(4).tolist())),
        landings=len(events), landings_by_leg=counts,
        pairs=len(pairs), pairs_A=sum(e[1] == "A" for e in pairs),
        pairs_B=sum(e[1] == "B" for e in pairs), exchanges=len(exchanges),
        landing_events=[dict(tick=tick, leg=leg, rise_mm=round(1000*h, 4), unload_frames=tick-lo)
                        for tick, leg, lo, h in events],
        pair_events=[dict(tick=tick, pair=group, first_tick=first) for tick,group,first,_ in pairs],
        exchange_ticks=exchanges, **_walking(fields, completed, vx, original),
    )
    if "actions" in trace:
        actions = read("actions", (n-1, 12))
        result["clip_ratio"] = float(np.mean(np.abs(actions) > 1.))
    if "obs" in trace:
        obs = read("obs", (n-1, 57))
        if not np.allclose(obs[:,54:], [2*vx, 0., 0.], atol=1e-6, rtol=0):
            raise ValueError("Observation command differs from vx")
    return result
