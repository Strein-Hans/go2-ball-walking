"""Compare both MuJoCo suites against the H145 reference outcomes."""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = "66490756c0e3cc680ccded52f84944fe750e47228d655389ef1f52fb62fd97fd"


def main(short, minute):
    with (ROOT / "paired.csv").open(encoding="utf8", newline="") as f:
        refs = {(r["group"], int(r["seed"]), r["direction"]): r for r in csv.DictReader(f)}
    if len(refs) != 68:
        raise ValueError("Reference needs 68 unique trials")
    bad = []
    for folder, horizon in [(short, 15), (minute, 60)]:
        result = json.loads((Path(folder) / "meta.json").read_text(encoding="utf8"))
        if result["onnx"] != MODEL or result["horizon_s"] != horizon:
            raise ValueError(f"Incorrect model or horizon in {folder}")
        for t in result["trials"]:
            group = ("minute" if horizon == 60 else "zero" if t["cmd"] == 0
                     else "first" if t["direction"] == "none" else "pulse")
            k = (group, t["seed"], t["direction"])
            ref = refs.pop(k)
            ok = (t["success"] if group == "zero" else t["walk_pass"] if horizon == 60
                  else t["walk_pass"] and t["stage0_pass"])
            if (float(ref["cmd"]) != t["cmd"] or int(ref["mj_pass"]) != int(ok)
                    or int(ref["mj_exchanges"]) != t["exchanges"]
                    or abs(float(ref["mj_seconds"]) - t["survival_s"]) > 1e-6):
                bad.append(k)
    if bad or refs:
        raise SystemExit(f"Different: {bad}. Missing: {list(refs)}")
    print("PASS: 68 MuJoCo trials match H145 reference results.")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python compare.py SHORT_FOLDER MINUTE_FOLDER")
    main(*sys.argv[1:])