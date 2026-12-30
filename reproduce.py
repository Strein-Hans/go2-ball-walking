"""Reproduce the 24-feature feedback experiment with CPU MuJoCo."""
from phase10_feedback import TRAIN, SCENE, DATA, P2, ROOT, collect, trial, np
from phase10_feedback_policy import DifferenceFeedback
from validate_v2 import build_scene
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import hashlib

MODEL = ROOT / "policies/difference.npz"


def rebuild(workers, out):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        obs, prior, residual = map(np.vstack, zip(*pool.map(collect, TRAIN)))
    indices = np.random.default_rng(42).permutation(len(obs))
    features = np.concatenate((obs[:, 30:42] - prior, obs[:, 18:30]), axis=1)
    bank, delta = features[indices], residual[indices]
    np.savez_compressed(out / "rebuilt.npz", bank=bank, residual=delta)
    with np.load(MODEL, allow_pickle=False) as old:
        np.testing.assert_array_equal(old["bank"], bank)
        np.testing.assert_array_equal(old["residual"], delta)
    print("Rebuilt 7500 rows from 10 demonstrations. Both arrays match.")


def run(job):
    group, seed, seconds, force, folder = job
    actor = DifferenceFeedback(P2, MODEL)
    r = trial(actor, seed, folder, seconds, .04, force)
    if seconds != 15:
        r["walk6"] = r["pass6"] = None
    print(group, seed, "walk", r["walk_pass"], "ball dx (m)", round(r["dx_total"], 4), flush=True)
    return dict(r, survival_s=r["seconds"])


def main():
    if not __debug__:
        raise RuntimeError("Run without python -O.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, help="New results directory")
    p.add_argument("--full", action="store_true")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--workers", type=int, default=4, choices=range(1, 17))
    args = p.parse_args()
    out = (args.out or ROOT / ("runs/full" if args.full else "runs/demo")).resolve()
    if out.exists():
        p.error(f"{out} exists. Supply a new directory with --out.")
    out.mkdir(parents=True)
    asset = ROOT / "third_party/unitree_go2"
    for name, digest in json.loads((asset / "SOURCE.json").read_text(encoding="utf8"))["sha256"].items():
        if hashlib.sha256((asset / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Asset changed: {name}")
    teacher = json.loads((DATA / "meta.json").read_text(encoding="utf8"))
    if hashlib.sha256(SCENE.read_bytes()).hexdigest() != teacher["scene_sha256"]:
        raise ValueError("The scene file changed.")
    if args.rebuild:
        rebuild(args.workers, out)
    mismatches = []
    groups = [("test", 20, 15, 0), ("minute", 4, 60, 0), ("push", 8, 15, 4)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group, n, seconds, force in groups if args.full else [("test", 1, 15, 0)]:
            folder = out / group
            folder.mkdir()
            ref = json.loads((ROOT / f"expected/{group}.json").read_text(encoding="utf8"))
            if hashlib.sha256(MODEL.read_bytes()).hexdigest() != ref["model_sha256"]:
                raise ValueError("The policy dictionary changed.")
            seeds = list(range(136710, 136710+n))
            rows = list(pool.map(run, [(group, s, seconds, force, folder) for s in seeds]))
            expected = {r["seed"]: r for r in ref["trials"]}
            for r in rows:
                e = expected[r["seed"]]
                for k in ("success", "walk_pass", "reason", "seconds", "push_applied_s"):
                    if r[k] != e[k]:
                        mismatches.append([group, r["seed"], k, r[k], e[k]])
            build_scene(folder / "scene.xml", True, .5, 1.5)
            (folder / f"{seeds[0]}.npz").rename(folder / "trace.npz")
            (folder / "results.json").write_text(json.dumps({"trials": rows}, indent=2), encoding="utf8")
            print(group, sum(r["walk_pass"] for r in rows), "/", n, "passed")
    (out / "differences.json").write_text(json.dumps(mismatches, indent=2), encoding="utf8")
    if mismatches:
        raise SystemExit(f"Results differ. See {out / 'differences.json'}")
    print("PASS", out)


if __name__ == "__main__":
    main()
