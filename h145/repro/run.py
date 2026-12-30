"""Headless Go2 twin replay. No training framework required."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from statistics import fmean

import mujoco as mj
import numpy as np
import onnxruntime as ort
from phase10_mj import RecurrentONNX, DEFAULT_SCENE, run_one, Probe, DIRECTIONS

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "frozen.onnx"
REGULAR = [(.04, i, "none") for i in range(185501, 185521)]
PULSE = [(.04, i, d) for i in range(185501, 185505) for d in ("xm","xp","yp","ym","byp","bym")]
ZERO = [(0., i, "none") for i in range(185501, 185505)]
SUITES = {"regular": REGULAR, "perturbed": PULSE, "zero": ZERO, "all": REGULAR + PULSE + ZERO,
          "minute": REGULAR}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    entries = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in entries:
        expected, name = line.split("  ", 1)
        if sha(ROOT / name) != expected:
            raise ValueError(f"Package checksum mismatch: {name}")
    print(f"Verified {len(entries)} package files.", flush=True)


@lru_cache(maxsize=1)
def objects():
    return RecurrentONNX(MODEL), Probe(DEFAULT_SCENE)


def simulate(job):
    cmd, seed, direction, seconds, folder = job
    actor, scene = objects()
    row, trace = run_one(actor, seed, cmd, direction, seconds, scene=scene)
    name = f"trial-{round(cmd*100):02d}-{seed}-{direction}"
    row.update(name=name, seed=seed, cmd=cmd, direction=direction,
               peak_yaw_est=float(trace["next_memory"][-1, 2]))
    with (folder / (name + ".npz")).open("xb") as file:
        np.savez_compressed(file, **trace)
    print(name, "survival_s", row["survival_s"], "reason", row["reason"], flush=True)
    return row


def summary(rows, seconds):
    result = {}
    for key in ("regular", "perturbed", "zero"):
        group = [r for r in rows if ("zero" if not r["cmd"] else
                 "regular" if r["direction"] == "none" else "perturbed") == key]
        if not group:
            continue
        full = [r for r in group if r["success"]]
        stats = dict(n=len(group), survived=len(full), mean_survival_s=fmean(r["survival_s"] for r in group))
        if key == "zero":
            stats["mean_ball_drift_m"] = fmean(r["ball_drift_m"] for r in group)
        else:
            stats.update(walk_pass=sum(r["walk_pass"] for r in group),
                         mean_exchanges=fmean(r["exchanges"] for r in group),
                         mean_peak_tilt_deg=fmean(r["peak_tilt_deg"] for r in group),
                         full_window_n=len(full),
                         mean_ball_dx_m=fmean(r["dx_ball_m"] for r in full) if full else None,
                         mean_abs_ball_dy_m=fmean(abs(r["dy_ball_m"]) for r in full) if full else None,
                         mean_base_dx_m=fmean(r["dx_base_m"] for r in full) if full else None)
            if seconds == 15:
                stats.update(stage0_pass=sum(r["stage0_pass"] for r in group),
                             both_pass=sum(r["walk_pass"] and r["stage0_pass"] for r in group))
        result[key] = stats
    return result


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so validation checks remain enabled.")
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--suite", choices=SUITES)
    mode.add_argument("--test", action="store_const", const="all", dest="suite", help="All 48 fixed 15 s cases")
    mode.add_argument("--verify", action="store_true", help="Only check file integrity")
    p.add_argument("--seed", type=int, help="Single trial seed, default 185521")
    p.add_argument("--cmd", type=float, choices=(0., .04), help="Forward speed in m/s, default 0.04")
    p.add_argument("--direction", choices=DIRECTIONS, help="Single velocity pulse at 2 s, default none")
    p.add_argument("--duration", type=int, choices=(15, 60), help="Single trial duration in seconds")
    p.add_argument("--workers", type=int, default=4, help="Maximum number of worker processes")
    p.add_argument("--out", type=Path, help="New output directory, defaults to runs/<time>")
    a = p.parse_args()
    if a.workers < 1:
        p.error("--workers must be positive")
    if a.verify:
        verify()
        return
    if a.suite:
        if any(x is not None for x in (a.seed, a.cmd, a.direction, a.duration)):
            p.error("Suites have fixed seeds, commands, directions and durations")
        cases = SUITES[a.suite]
        seconds = 60. if a.suite == "minute" else 15.
    else:
        seed = 185521 if a.seed is None else a.seed
        if seed < 0:
            p.error("Choose a nonnegative seed")
        cases = [(.04 if a.cmd is None else a.cmd, seed, a.direction or "none")]
        seconds = float(a.duration or 15)
    verify()
    folder = a.out or Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(exist_ok=False, parents=True)
    jobs = [(cmd, seed, d, seconds, folder) for cmd, seed, d in cases]
    workers = min(a.workers, len(jobs))
    if workers == 1:
        rows = list(map(simulate, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(simulate, jobs))
    report = dict(simulator="MuJoCo", version=mj.__version__, ort=ort.__version__, numpy=np.__version__,
                  dt=.02, physics_dt=.002, pulse_s=2., horizon_s=seconds,
                  onnx=sha(MODEL), xml_sha=sha(DEFAULT_SCENE), delta_xy_world_m_s=DIRECTIONS,
                  summary=summary(rows, seconds), trials=rows)
    (folder / "meta.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print("Saved to", folder)


if __name__ == "__main__":
    main()
