import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pybullet as p
from PIL import Image
from ipscene.geometry import transform, yaw
from ipscene import physics as sim, planning


def preview(target, direction, span, file):
    distance = max(0.7, 1.25 * max(span))
    side = np.array([0.56, -0.45, 0.64])
    eye = target + distance * (-direction + side)
    view = p.computeViewMatrix(eye, target, [0, 0, 1])
    projection = p.computeProjectionMatrixFOV(52, 1, 0.01, 50)
    pixels = p.getCameraImage(512, 512, view, projection, renderer=p.ER_TINY_RENDERER)[2]
    Image.fromarray(np.asarray(pixels, dtype=np.uint8).reshape(512, 512, 4)).convert("RGB").save(
        file
    )


def pose_from_record(row):
    pos = np.array(row["xyz"], float)
    angle = float(row["yaw_deg"])
    if pos.shape != (3,) or not np.isfinite([*pos, angle]).all():
        raise ValueError("Invalid release pose")
    T = transform(pos)
    T[:3, :3] = yaw(angle)
    return T


def rule(asset, spec, mid, d, u, v, span, depth, angle, rel, rng):
    mode, coord, a, b = spec
    if mode == "Random":
        angle = rng.uniform(0, 360)
    ext = abs(yaw(angle)) @ asset.size
    if coord == "R":
        offset = (np.array([a, b]) - 0.5) * span
    elif coord == "A":
        offset = np.array([a - mid @ u, b - mid @ v])
    else:
        offset = (rng.random(2) - 0.5) * np.maximum(span - [abs(u) @ ext, abs(v) @ ext], 0)
    target = mid + u * offset[0] + v * offset[1]
    if rel == "C":
        target += d * depth * 0.5
    center = target - d * (abs(d) @ ext) / 2
    return dict(xyz=(center - [0, 0, ext[2] / 2]).tolist(), yaw_deg=float(angle))


def direct(strategy, asset, spec, parent, rel, side, frames, bodies, size, rng, replay=None):
    mid, d, u, v, span, depth, angle = sim.basis(parent, rel, side, frames, size)
    host = bodies[parent]
    history = []
    if strategy == "rule":
        history = [rule(asset, spec, mid, d, u, v, span, depth, angle, rel, rng)]
    elif replay is not None and not isinstance(replay, dict):
        if not 1 <= len(replay) <= 3:
            raise ValueError("Expected one prediction and at most two revisions")
        history = replay[: 1 if strategy == "llm" else 3]
    else:
        system = "Predict the object's final pose directly. Return JSON with xyz (bottom center in world meters), yaw_deg (counterclockwise from +X), and accept (boolean). Z is up. Place without penetrating nearby objects. For revisions inspect the rendered placement. Return the unchanged pose with accept=true if satisfactory."
        data = dict(
            room=list(size),
            item=asset.key,
            dimensions=asset.size.tolist(),
            support=parent,
            relation=rel,
            side=side,
            placement=list(spec),
            surface=mid.tolist(),
            gravity=d.tolist(),
            support_axes=[u.tolist(), v.tolist()],
            span=span.tolist(),
            objects={k: sim.box(b).tolist() for k, b in bodies.items()},
        )
        history.append(replay["initial"] if replay else planning.chat(system, json.dumps(data)))
        if strategy == "llm-star":
            with TemporaryDirectory() as tmp:
                file = Path(tmp) / "placement.png"
                for _ in range(2):
                    before = history[-1]
                    body = sim.load(asset, pose_from_record(before))
                    try:
                        preview(np.array(before["xyz"]) + [0, 0, asset.size[2] / 2], d, span, file)
                    finally:
                        p.removeBody(body)
                    reply = planning.chat(system, json.dumps(dict(data, previous=before)), file)
                    if reply.get("accept"):
                        break
                    history.append(reply)
    T = pose_from_record(history[-1])
    body = sim.load(asset, T, False)
    try:
        offset = np.linalg.inv(sim.pose(body)) @ T
        if not sim.mass_points(body):
            return None, dict(stable=False, reason="zero mass", predictions=history)
        info = sim.settle(body, host, d)
        final = sim.pose(body) @ offset
        if rel == "C":
            dist = (final[:3, 3] - mid) @ d
            if not asset.size[2] - 0.003 <= dist <= depth + 0.003:
                info["stable"] = False
        info.update(predictions=history, gravity=d.tolist(), replayed=replay is not None)
        return final, info
    finally:
        p.removeBody(body)
