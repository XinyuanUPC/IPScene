import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse, json, tempfile
import numpy as np
import pybullet as p
from ipscene import planning, physics
from ipscene.assets import restore
from evaluation.metrics import follow, navigation, PROXIES
from ipscene.geometry import apply
from ipscene.architecture import architecture


def run_trial(scene, assets, trial, plan=None, model=None):
    trial = trial.copy()
    proxy = trial.get("proxy")
    if proxy:
        trial.update({k: v for k, v in PROXIES[proxy].items() if k != "boxes"})
    key = trial["target"]
    if key not in scene["objects"]:
        raise ValueError(f"Unknown target {key}")
    room = physics.start(scene["size"], architecture(scene))
    bodies = {
        k: physics.load(assets[v["asset"]], np.array(v["transform"]))
        for k, v in scene["objects"].items()
    }
    if plan is None:
        context = dict(
            size=scene["size"],
            openings=architecture(scene),
            robot=trial.copy(),
            boxes={k: physics.box(b).tolist() for k, b in bodies.items()},
        )
        context["robot"].pop("urdf", None)
        plan = planning.chat(
            "Plan a collision-free route to see the target. Return JSON with waypoints, a list of [x,y,yaw_deg] in meters, positive rotation counterclockwise from +X. Avoid walls and obstacles with the stated robot radius. Finish facing the visible target within two meters.",
            json.dumps(context),
            model=model,
        )
    final = follow(trial, plan["waypoints"], [*room.values(), *bodies.values()])
    trial.update(start=trial["pose"], waypoints=plan["waypoints"], pose=final)
    obj = scene["objects"][key]
    tris = np.vstack(
        [
            apply(v, np.array(obj["transform"]))[f]
            for _, v, f in assets[obj["asset"]].parts(visual=True)
        ]
    )
    return trial, navigation(trial, bodies, {key: tris})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scene", type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--target", required=True)
    parser.add_argument("--start", nargs=3, type=float, required=True)
    body = parser.add_mutually_exclusive_group()
    body.add_argument("--robot", type=Path)
    body.add_argument("--proxy", choices=sorted(PROXIES))
    parser.add_argument("--model")
    parser.add_argument("--radius", type=float, default=0.3)
    parser.add_argument("--height", type=float, default=1.0)
    parser.add_argument("--base-z", type=float, default=0.0)
    parser.add_argument("--eye", type=float, default=0.9)
    parser.add_argument("--waypoints", type=Path)
    parser.add_argument("--out", type=Path, default=Path("navigation.json"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        scene, assets = restore(args.scene, Path(tmp), args.assets)
        if args.target not in scene["objects"]:
            parser.error("Unknown target")
        trial = dict(
            target=args.target,
            pose=args.start,
            radius=args.radius,
            height=args.height,
            eye=args.eye,
            base_z=args.base_z,
        )
        if args.robot:
            trial["urdf"] = str(args.robot.resolve())
        if args.proxy:
            trial["proxy"] = args.proxy
        p.connect(p.DIRECT)
        try:
            trial, stats = run_trial(
                scene,
                assets,
                trial,
                planning.read(args.waypoints) if args.waypoints else None,
                args.model,
            )
            planning.write(args.out, {args.scene.name: dict(navigation=[trial])})
            print(json.dumps(stats, indent=2))
        finally:
            p.disconnect()


if __name__ == "__main__":
    main()
