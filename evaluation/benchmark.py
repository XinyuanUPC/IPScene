import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse, os, tempfile
from collections import defaultdict
import pybullet as p
from ipscene import planning
from evaluation import experiments as exp
from ipscene.assets import restore
from evaluation.metrics import measure
from evaluation.aggregation import pool, human, rate, mean
from evaluation.navigate import run_trial
from main import main as generate


def build(source, config, variant, row, dest, args):
    if variant in config.get("external", []):
        file = source / variant / "scene.json"
        if not file.is_file():
            raise FileNotFoundError(file)
        return [file]
    count = 1 if args.smoke else config["candidates"]
    opts = [
        "--assets",
        source / "assets",
        "--out",
        dest,
        "--seed",
        row["seed"],
        "--count",
        count,
        "--workers",
        args.workers,
    ]
    if args.smoke:
        opts.extend(["--iterations", 15])
    if args.live and config["label"] in ("tab1", "tab:physcene"):
        opts.extend(["--prompt", (source / "prompt.txt").read_text(encoding="utf8")])
        if (source / "catalog.json").exists():
            opts.extend(["--catalog", source / "catalog.json"])
    else:
        meta = source / "meta.json"
        plan = source / "layout.json"
        if variant.startswith("LT1"):
            basic = source / "basic.json"
            if not basic.exists():
                if not (args.live or args.smoke):
                    raise FileNotFoundError(basic)
                basic = dest.parent / "basic.json"
                if not basic.exists():
                    basic.parent.mkdir(exist_ok=True, parents=True)
                    planning.write(
                        basic, exp.initial(planning.read(meta), planning.read(plan), args.smoke)
                    )
            plan = basic
        if variant.startswith("edited"):
            edited = source / "edited.json"
            if not edited.exists():
                if not args.live:
                    raise FileNotFoundError(edited)
                edited = dest.parent / "edited" / "layout.json"
                if not edited.exists():
                    edits = planning.read(source / "edits.json")
                    if len(edits) != config["requests"]:
                        raise ValueError("Expected five requests")
                    opts.extend(["--edit", "\n".join(edits)])
                    edited = plan
            plan = edited
        opts.extend(["--meta", meta, "--layout", plan])
    opts.extend(config.get("variants", {}).get(variant, []))
    generate(list(map(str, opts)))
    return [dest / f"layout_{i}" / "scene.json" for i in range(count)]


def evaluate_one(file, config, variant, source, args, results, labels, nav, candidate):
    with tempfile.TemporaryDirectory() as tmp:
        scene, assets = restore(file, Path(tmp))
        p.connect(p.DIRECT)
        try:
            if "proxies" in config:
                data = planning.read(source / "trial.json")
                for model, env in config["models"].items():
                    for proxy in config["proxies"]:
                        key = "/".join([variant, model, proxy])
                        if args.smoke:
                            plan = dict(waypoints=data["waypoints"])
                        elif args.live:
                            plan = None
                        else:
                            plan = dict(waypoints=data["routes"][variant][model][proxy])
                        trial = dict(target=data["target"], pose=data["start"], proxy=proxy)
                        record, stats = run_trial(
                            scene, assets, trial, plan, os.environ[env] if args.live else None
                        )
                        nav[key].append(dict(scene=source.name, **record, **stats))
                return
            data = (
                planning.read(source / "labels.json") if (source / "labels.json").exists() else {}
            )
            for radius in config.get("radii", [0.35]):
                key = str(radius) if "radii" in config else variant
                row = measure(scene, assets, radius)
                row.update(input=source.name, candidate=candidate)
                results[key].append(row)
                labels[key].append(data.get(variant, {}).get(str(candidate), {}))
        finally:
            p.disconnect()


def run(name, args):
    config = exp.TABLES[name]
    rows = exp.manifest(config, args.manifests)
    out = args.out / name
    out.mkdir(exist_ok=True, parents=True)
    write = planning.write
    if name == "raters":
        return exp.assignments(rows, out, config)
    if name == "placement":
        p.connect(p.DIRECT)
        try:
            return exp.placement(
                rows,
                out / "fixture" if args.smoke else args.inputs / "placement",
                config,
                out,
                args.smoke,
                args.live,
            )
        finally:
            p.disconnect()
    results, labels, nav = defaultdict(list), defaultdict(list), defaultdict(list)
    if args.smoke:
        rows = rows[:1]
    if args.limit:
        rows = rows[: args.limit]
    variants = list(config.get("variants", {"full": []}))
    if args.external:
        variants.extend(config.get("external", []))
    for row in rows:
        dest = out / row["id"]
        source = dest / "fixture" if args.smoke else args.inputs / row["id"]
        if args.smoke:
            exp.make_fixture(source, 1)
        for variant in variants:
            files = build(source, config, variant, row, dest / variant, args)
            for i, file in enumerate(files):
                evaluate_one(file, config, variant, source, args, results, labels, nav, i)
    if nav:
        write(out / "trials.json", nav)
        return {
            key: dict(
                trials=len(t),
                SR_pct=rate(sum(v["success"] for v in t), len(t)),
                NE_m=mean([v["NE_m"] for v in t]),
            )
            for key, t in nav.items()
        }
    write(out / "observations.json", results)
    return {key: {**pool(v), **human(labels[key])} for key, v in results.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("table", choices=[*exp.TABLES, "all"])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--live", action="store_true")
    parser.add_argument("--inputs", type=Path, default=Path("inputs"))
    parser.add_argument("--out", type=Path, default=Path("runs/tables"))
    parser.add_argument("--manifests", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--external", action="store_true")
    args = parser.parse_args()
    if args.live and (args.inputs / "synthetic.json").exists():
        parser.error("Synthetic inputs are offline only")
    if args.smoke and args.external:
        parser.error("Supply real comparison scenes for --external")
    if args.limit and (args.limit < 1 or args.table in ("placement", "raters", "all")):
        parser.error("Use --limit for one scene-based table")
    for name in exp.TABLES if args.table == "all" else [args.table]:
        output = args.out / name / "summary.json"
        if output.exists():
            parser.error(f"Use a new output folder for {name}")
        result = run(name, args)
        planning.write(
            output,
            dict(
                mode="synthetic smoke"
                if args.smoke
                else "synthetic inputs"
                if (args.inputs / "synthetic.json").exists()
                else "live"
                if args.live
                else "replay",
                protocol=exp.TABLES[name],
                results=result,
            ),
        )
        print(output, flush=True)


if __name__ == "__main__":
    main()
