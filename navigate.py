import argparse, json, tempfile
from pathlib import Path
import numpy as np
import pybullet as p
from ipscene import planning, physics
from ipscene.metrics import restore, follow, measure


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scene", type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--target", required=True)
    parser.add_argument("--start", nargs=3, type=float, required=True)
    parser.add_argument("--robot", type=Path)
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
        p.connect(p.DIRECT)
        try:
            room = physics.start(scene["size"])
            bodies = {
                k: physics.load(assets[v["asset"]], np.array(v["transform"]))
                for k, v in scene["objects"].items()
            }
            if args.waypoints:
                plan = planning.read(args.waypoints)
            else:
                context = dict(
                    size=scene["size"],
                    robot=trial.copy(),
                    boxes={k: physics.box(b).tolist() for k, b in bodies.items()},
                )
                context["robot"].pop("urdf", None)
                plan = planning.chat(
                    "Plan a collision-free route to see the target. Return JSON with waypoints, a list of [x,y,yaw_deg] in meters, positive rotation counterclockwise from +X. Avoid room boundaries and boxes with the stated robot radius. Finish facing the visible target within two meters.",
                    json.dumps(context),
                )
            final = follow(trial, plan["waypoints"], [*room.values(), *bodies.values()])
            trial.update(start=args.start, waypoints=plan["waypoints"], pose=final)
            notes = dict(navigation=[trial])
            stats = measure(scene, assets, annotations=notes)
            planning.write(args.out, {"scene.json": notes})
            print(json.dumps(stats["navigation"], indent=2))
        finally:
            p.disconnect()


if __name__ == "__main__":
    main()
