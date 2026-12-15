import argparse, os, tempfile, time
from pathlib import Path
import pybullet as p
from ipscene import planning, demo
from ipscene.assets import load_assets
from ipscene.idlo import Layout
from ipscene.physics import assemble
from ipscene.export import export


def main():
    parser = argparse.ArgumentParser()
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--prompt")
    src.add_argument("--meta", type=Path)
    src.add_argument("--demo", action="store_true")
    src.add_argument("--image-only", action="store_true")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    parser.add_argument("--layout", type=Path)
    parser.add_argument("--edit")
    parser.add_argument("--radius", type=float, default=0.35)
    parser.add_argument("--single-box", action="store_true")
    parser.add_argument("--no-space", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--images", action="store_true")
    parser.add_argument("--infer-rigid", type=Path)
    parser.add_argument("--out", type=Path, default=Path("result"))
    parser.add_argument("--candidate", default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--path", choices=["line", "astar", "off"], default="line")
    parser.add_argument("--no-propagation", action="store_true")
    parser.add_argument("--no-idlo", action="store_true")
    parser.add_argument("--iterations", type=int)
    args = parser.parse_args()
    if args.edit and not args.layout:
        parser.error("Editing requires --layout")
    if args.radius <= 0:
        parser.error("Expected positive radius")
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    if args.image_only and not args.reference:
        parser.error("Missing --reference")
    if args.demo:
        meta = demo.make(out)
        args.assets = out / "assets"
    elif args.meta:
        meta = planning.read(args.meta)
    else:
        meta = planning.chat(
            planning.prompt("meta"), args.prompt or "Describe the reference room.", args.reference
        )
    planning.write(out / "meta.json", meta)
    if args.images:
        planning.images(meta, out / "images")
    if args.prepare:
        return
    if args.infer_rigid:
        planning.infer_rigid(meta, args.assets, args.infer_rigid)
    keys = [obj["key"] for obj in meta["primary"] + meta["secondary"]]
    with tempfile.TemporaryDirectory() as cache:
        assets = load_assets(args.assets, keys, Path(cache))
        if args.layout:
            layout = planning.read(args.layout)
        elif args.demo:
            layout = demo.layout(assets, meta)
        else:
            layout = planning.reason(meta, assets, args.reference)
        if args.edit:
            layout = planning.reason(meta, assets, args.reference, args.edit, layout)
        if not layout["Pr"] or len(layout["Pr"]) != len(layout["Re"]):
            raise ValueError("Expected one relation string per candidate and at least one candidate")
        planning.write(out / "layout.json", layout)
        size = planning.size(meta, layout)
        candidates = range(len(layout["Pr"])) if args.candidate == "all" else [int(args.candidate)]
        p.connect(p.DIRECT)
        try:
            for i in candidates:
                dest = out / f"layout_{i}"
                dest.mkdir(exist_ok=True)
                start = time.perf_counter()
                items, secondary, relations = planning.parse(layout, i, assets, args.seed + i)
                if args.single_box:
                    for item in items:
                        item.dual = item.geo[None]
                solver = Layout(
                    items, size, meta.get("door"), args.path, not args.no_propagation, args.radius
                )
                stats = {} if args.no_idlo else solver.run(args.iterations, not args.no_space)
                records, attempts = assemble(
                    items, secondary, relations, assets, size, args.seed + i
                )
                scene = dict(
                    size=size.tolist(),
                    room=meta,
                    door=meta.get("door"),
                    assets=os.path.relpath(args.assets.resolve(), dest)
                    if args.assets.resolve().drive == dest.drive
                    else str(args.assets.resolve()),
                    candidate=i,
                    idlo=stats,
                    objects=records,
                    attempts=attempts,
                    layout_seconds=time.perf_counter() - start,
                )
                scene["settings"] = dict(
                    seed=args.seed + i,
                    path=args.path,
                    propagation=not args.no_propagation,
                    space=not args.no_space,
                    radius=args.radius,
                    single_box=args.single_box,
                    idlo=not args.no_idlo,
                )
                export(scene, assets, dest)
                print(i, stats, len(records), "objects", flush=True)
        finally:
            p.disconnect()


if __name__ == "__main__":
    main()
