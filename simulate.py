import argparse
import json
import tempfile
import time
from pathlib import Path
import numpy as np
import pybullet as p
from ipscene import physics
from ipscene.architecture import architecture
from ipscene.metrics import restore
from ipscene.planning import write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scene", type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--steps", type=int, default=480)
    parser.add_argument(
        "--drive", nargs=3, action="append", default=[], metavar=("ID", "JOINT", "VALUE")
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        scene, assets = restore(args.scene, Path(tmp), args.assets)
        p.connect(p.GUI if args.gui else p.DIRECT)
        try:
            physics.start(scene["size"], architecture(scene))
            joints = {}
            for key, row in scene["objects"].items():
                body = physics.load(
                    assets[row["asset"]],
                    np.array(row["transform"]),
                    row["primary"] or row["relation"] == "A",
                )
                for i in range(p.getNumJoints(body)):
                    info = p.getJointInfo(body, i)
                    if info[2] != p.JOINT_FIXED:
                        joints[key, info[1].decode()] = (body, i, info)
            for key, name, value in args.drive:
                body, i, info = joints[key, name]
                q = float(value)
                low, high = info[8:10]
                if low <= high and not low <= q <= high:
                    raise ValueError(f"{name} outside [{low}, {high}]")
                p.setJointMotorControl2(
                    body,
                    i,
                    p.POSITION_CONTROL,
                    targetPosition=q,
                    force=info[10] if info[10] > 0 else 50,
                    maxVelocity=info[11] if info[11] > 0 else 1,
                )
            p.setGravity(0, 0, -9.81)
            for _ in range(args.steps):
                p.stepSimulation()
                if args.gui:
                    time.sleep(physics.DT)
            report = [
                dict(object=k, joint=name, position=p.getJointState(b, i)[0], limits=info[8:10])
                for (k, name), (b, i, info) in joints.items()
            ]
            if args.out:
                write(args.out, report)
            print(json.dumps(report, indent=2))
        finally:
            p.disconnect()


if __name__ == "__main__":
    main()
