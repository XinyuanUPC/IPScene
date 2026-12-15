import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse, json, tempfile
import pybullet as p
from ipscene.planning import read, write
from ipscene.assets import restore
from evaluation.metrics import measure
from evaluation.aggregation import pool, human, preliminary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--radius", type=float, default=0.35)
    parser.add_argument("--corners", action="store_true")
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--preliminary", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    files = sorted(args.source.rglob("scene.json")) if args.source.is_dir() else [args.source]
    if not files:
        parser.error("No scene.json found")
    root = args.source if args.source.is_dir() else args.source.parent
    notes = read(args.annotations) if args.annotations else {}
    results = {}
    p.connect(p.DIRECT)
    try:
        for file in files:
            key = file.relative_to(root).as_posix()
            with tempfile.TemporaryDirectory() as tmp:
                scene, assets = restore(file, Path(tmp), args.assets)
                results[key] = measure(scene, assets, args.radius, notes.get(key), args.corners)
    finally:
        p.disconnect()
    if set(notes) - set(results):
        parser.error("Annotation path missing from input: " + str(set(notes) - set(results)))
    summary = pool(list(results.values()))
    summary.update(human(notes.values()))
    report = dict(summary=summary, radius=args.radius, corners=args.corners, scenes=results)
    if args.preliminary:
        report["preliminary"] = preliminary(read(args.preliminary))
    write(args.out or root / "metrics.json", report)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
