import argparse, os, tempfile, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import hashlib
import pybullet as p
from ipscene import planning, demo
from ipscene.assets import load_assets
from ipscene.idlo import Layout
from ipscene.physics import assemble
from ipscene.export import export


def init_worker(data):
    global job
    job = data


def execute(i, data=None):
    args, meta, layout, assets, shared, poses = data or job
    dest = args.out / f"layout_{i}"
    dest.mkdir(exist_ok=True)
    start = time.perf_counter()
    size = planning.size(meta, layout)
    items, secondary, relations = planning.parse(layout, i, assets, args.seed + i)
    if args.single_box:
        for item in items:
            item.dual = item.geo[None]
    stats = {}
    if not args.no_idlo:
        solver = Layout(
            items,
            size,
            meta.get("door"),
            args.path,
            not args.no_propagation,
            args.radius,
            meta.get("windows"),
        )
        stats = solver.run(args.iterations, not args.no_space)
    solved = time.perf_counter()
    p.connect(p.DIRECT)
    try:
        records, attempts = assemble(
            items,
            secondary,
            relations,
            assets,
            size,
            args.seed + i,
            meta,
            args.placement,
            poses.get(str(i), poses) if poses is not None else None,
        )
    finally:
        p.disconnect()
    placed = time.perf_counter()
    root = args.assets.resolve()
    scene = dict(
        size=size.tolist(),
        room=meta,
        door=meta.get("door"),
        assets=os.path.relpath(root, dest) if root.drive == dest.drive else str(root),
        candidate=i,
        idlo=stats,
        objects=records,
        attempts=attempts,
    )
    scene["settings"] = dict(
        seed=args.seed + i,
        path=args.path,
        propagation=not args.no_propagation,
        space=not args.no_space,
        radius=args.radius,
        single_box=args.single_box,
        idlo=not args.no_idlo,
        placement=args.placement,
    )
    export(scene, assets, dest)
    end = time.perf_counter()
    timing = dict(
        **shared,
        worker_pid=os.getpid(),
        idlo_seconds=solved - start,
        placement_seconds=placed - solved,
        export_seconds=end - placed,
        worker_seconds=end - start,
    )
    elapsed = shared["shared_seconds"] + end - shared["dispatch"]
    timing.pop("dispatch")
    timing["single_seconds"] = elapsed if shared["single_live"] else None
    scene.update(timing=timing, layout_seconds=elapsed)
    planning.write(dest / "scene.json", scene)
    return dict(candidate=i, objects=len(records), seconds=elapsed, **timing)


def digest(meta):
    import json

    return hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()


def main(argv=None):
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
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--count", type=int)
    parser.add_argument("--placement", choices=["gbop", "rule", "llm", "llm-star"], default="gbop")
    parser.add_argument("--poses", type=Path)
    args = parser.parse_args(argv)
    if args.workers < 1 or args.count is not None and args.count < 1:
        parser.error("Expected positive workers and count")
    if args.edit and not args.layout:
        parser.error("Editing requires --layout")
    if args.radius <= 0:
        parser.error("Expected positive radius")
    out = args.out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    if args.image_only and not args.reference:
        parser.error("Missing --reference")
    start = time.perf_counter()
    t1 = None
    carried = 0.0
    if args.demo:
        meta = demo.make(out)
        args.assets = out / "assets"
        start = time.perf_counter()
    elif args.meta:
        meta = planning.read(args.meta)
        sidecar = args.meta.with_suffix(".timing.json")
        if sidecar.is_file() and not args.layout:
            prior = planning.read(sidecar)
            if prior["meta_sha256"] == digest(meta):
                t1 = prior["t1_seconds"]
                carried = t1 or 0.0
    else:
        meta = planning.chat(
            planning.prompt("meta"), args.prompt or "Describe the reference room.", args.reference
        )
        t1 = time.perf_counter() - start
    planning.write(out / "meta.json", meta)
    planning.write(out / "meta.timing.json", dict(t1_seconds=t1, meta_sha256=digest(meta)))
    excluded = 0.0
    if args.images:
        gen = time.perf_counter()
        planning.images(meta, out / "images")
        excluded += time.perf_counter() - gen
    if args.prepare:
        return
    if args.infer_rigid:
        gen = time.perf_counter()
        planning.infer_rigid(meta, args.assets, args.infer_rigid)
        excluded += time.perf_counter() - gen
    get = time.perf_counter()
    if args.catalog:
        planning.retrieve(meta, args.catalog)
        planning.write(out / "retrieved.json", meta)
    keys = [obj["key"] for obj in meta["primary"] + meta["secondary"]]
    with tempfile.TemporaryDirectory() as cache:
        assets = load_assets(args.assets, keys, Path(cache))
        loaded = time.perf_counter()
        if args.layout:
            layout = planning.read(args.layout)
        elif args.demo:
            layout = demo.layout(assets, meta)
        else:
            layout = planning.reason(meta, assets, args.reference, count=args.count)
        if args.edit:
            layout = planning.reason(meta, assets, args.reference, args.edit, layout)
        planned = time.perf_counter()
        n = len(layout["Pr"])
        if n == 0 or n != len(layout["Re"]) or args.count and n != args.count:
            raise ValueError("Incorrect proposal count")
        planning.write(out / "layout.json", layout)
        candidates = list(range(n)) if args.candidate == "all" else [int(args.candidate)]
        if not set(candidates) <= set(range(n)):
            parser.error("Unknown candidate")
        workers = min(len(candidates), args.workers)
        poses = planning.read(args.poses) if args.poses else None
        dispatch = time.perf_counter()
        shared = dict(
            t1_seconds=t1,
            retrieval_load_seconds=loaded - get,
            t2_seconds=planned - loaded if not (args.demo or args.layout) else None,
            excluded_generation_seconds=excluded,
            shared_seconds=carried + dispatch - start - excluded,
            dispatch=dispatch,
            single_live=bool(
                n == 1 and t1 is not None and not (args.layout or args.demo or args.edit)
            ),
        )
        data = (args, meta, layout, assets, shared, poses)
        if workers == 1:
            reports = [execute(i, data) for i in candidates]
        else:
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=init_worker,
                initargs=(data,),
            ) as pool:
                reports = list(pool.map(execute, candidates))
        batch = carried + time.perf_counter() - start - excluded
        result = dict(
            workers=workers,
            batch_seconds=batch,
            seconds_per_output=batch / len(reports),
            candidates=reports,
        )
        planning.write(out / "timing.json", result)
        for row in reports:
            print(row["candidate"], row["objects"], "objects", round(row["seconds"], 3), "s")
        return result


if __name__ == "__main__":
    main()
