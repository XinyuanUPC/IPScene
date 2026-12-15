import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from ipscene import demo
from evaluation.experiments import TABLES, manifest, make_fixture, initial
from ipscene.planning import write, read


def placement(root, rows):
    folder = root / "assets"
    for i in range(20):
        width, depth, height = 1.1 + 0.05 * (i % 5), 0.9 + 0.05 * (i % 4), 0.65 + 0.02 * i
        demo.write_asset(folder, f"support_{i}", [((0, 0, 0), (width, depth, height), "b68851")])
    for i in range(25):
        demo.write_asset(
            folder,
            f"item_{i}",
            [
                (
                    (0, 0, 0),
                    (0.09 + 0.01 * (i % 6), 0.08 + 0.012 * (i % 4), 0.07 + 0.012 * i),
                    "40948a",
                )
            ],
        )
    predictions = {}
    for r in rows:
        i = int(r["support"].split("_")[1])
        x = 2 + (float(r["u"]) - 0.5) * (1.1 + 0.05 * (i % 5))
        y = 2 + (float(r["v"]) - 0.5) * (0.9 + 0.05 * (i % 4))
        predictions[r["id"]] = [
            dict(xyz=[x, y, 0.65 + 0.02 * i + gap], yaw_deg=0) for gap in (0.04, 0.01, 0)
        ]
    write(root / "predictions.json", predictions)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("table", choices=[*TABLES, "all"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new fixture directory")
    if args.limit is not None and args.limit < 1:
        parser.error("Expected a positive limit")
    args.out.mkdir(parents=True)
    write(
        args.out / "synthetic.json",
        dict(
            table=args.table,
            limit=args.limit,
            source="Generated fixtures and scripted model outputs",
        ),
    )
    for key in TABLES if args.table == "all" else [args.table]:
        config = TABLES[key]
        rows = manifest(config)
        if key == "placement":
            placement(args.out / "placement", rows)
            continue
        if key == "raters":
            continue
        for row in rows[: args.limit]:
            root = args.out / row["id"]
            if not root.exists():
                make_fixture(root, config["candidates"], int(row["seed"]))
            if config["manifest"] == "ablation":
                write(
                    root / "basic.json",
                    initial(read(root / "meta.json"), read(root / "layout.json"), True),
                )
            if key == "navigation":
                trial = dict(
                    target=row["fixture_target"],
                    start=[float(row[f"fixture_{k}"]) for k in ("x", "y", "yaw")],
                )
                end = {
                    "a1": [1.95, 2.5, 180],
                    "a3": [3.25, 1.9, 0],
                    "a4": [1.55, 2.9, 110],
                    "a5": [3.5, 2.9, 70],
                }[trial["target"]]
                route = [[2.43, 1.5, 90], end]
                trial["routes"] = {
                    s: {m: {p: route for p in config["proxies"]} for m in config["models"]}
                    for s in config["variants"]
                }
                write(root / "trial.json", trial)
    print(args.out)


if __name__ == "__main__":
    main()
