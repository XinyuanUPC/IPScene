import numpy as np
import pybullet as p
from scipy.spatial.transform import Rotation
from .geometry import transform, yaw
from .architecture import panels

DT = 1 / 240
DOWN = np.array([0.0, 0.0, -1.0])
TOL = 1e-4


def pose(body):
    return transform(*p.getBasePositionAndOrientation(body))


def reset(body, T):
    p.resetBasePositionAndOrientation(body, T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat())
    p.resetBaseVelocity(body, [0] * 3, [0] * 3)


def penetrates(a, b):
    return any(c[8] < -TOL for c in p.getClosestPoints(a, b, 0))


def solid(box):
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=(box[1] - box[0]) / 2)
    return p.createMultiBody(0, col, basePosition=box.mean(0))


def compound(boxes):
    col = p.createCollisionShapeArray(
        shapeTypes=[p.GEOM_BOX] * len(boxes),
        halfExtents=((boxes[:, 1] - boxes[:, 0]) / 2).tolist(),
        collisionFramePositions=boxes.mean(1).tolist(),
    )
    return p.createMultiBody(0, col)


def start(size, room=None):
    p.resetSimulation()
    p.setTimeStep(DT)
    p.setGravity(0, 0, 0)
    x, y, z = size
    surfaces = {wall: compound(boxes) for wall, boxes in panels(size, room)}
    surfaces["floor"] = solid(np.array([[0, 0, -0.1], [x, y, 0]]))
    surfaces["ceiling"] = solid(np.array([[0, 0, z], [x, y, z + 0.1]]))
    return surfaces


def load(asset, T, fixed=True):
    world = T @ asset.T
    b = p.loadURDF(
        str(asset.urdf),
        world[:3, 3],
        Rotation.from_matrix(world[:3, :3]).as_quat(),
        useFixedBase=fixed,
        globalScaling=asset.scale,
        flags=p.URDF_USE_INERTIA_FROM_FILE,
    )
    for i in range(p.getNumJoints(b)):
        if p.getJointInfo(b, i)[2] != p.JOINT_FIXED:
            p.setJointMotorControl2(b, i, p.POSITION_CONTROL, targetPosition=0, force=1e5)
    for i in range(-1, p.getNumJoints(b)):
        if "friction" in asset.meta:
            p.changeDynamics(b, i, lateralFriction=asset.meta["friction"])
    return b


def box(body):
    spans = [
        p.getAABB(body, i)
        for i in range(-1, p.getNumJoints(body))
        if p.getCollisionShapeData(body, i)
    ]
    if not spans:
        raise ValueError("Empty collision shape")
    return np.stack((np.min(np.array(spans)[:, 0], 0), np.max(np.array(spans)[:, 1], 0)))


def mass_points(b):
    return [
        (i, p.getDynamicsInfo(b, i)[0])
        for i in range(-1, p.getNumJoints(b))
        if p.getDynamicsInfo(b, i)[0] > 0
    ]


def center(b, i):
    return np.array(
        p.getBasePositionAndOrientation(b)[0]
        if i == -1
        else p.getLinkState(b, i, computeForwardKinematics=True)[0]
    )


def settle(b, host, direction):
    parts = mass_points(b)
    ref = None
    drift = angle = 0.0
    for k in range(1200):
        for i, m in parts:
            p.applyExternalForce(b, i, direction * (9.81 * m), center(b, i), p.WORLD_FRAME)
        p.stepSimulation()
        if k == 239:
            ref = pose(b)
        elif k >= 240:
            cur = pose(b)
            drift = max(drift, float(np.linalg.norm(cur[:3, 3] - ref[:3, 3])))
            angle = max(
                angle,
                float(
                    np.degrees(
                        np.arccos(np.clip((np.trace(cur[:3, :3].T @ ref[:3, :3]) - 1) / 2, -1, 1))
                    )
                ),
            )
    velocity = p.getBaseVelocity(b)
    stable = (
        bool(p.getClosestPoints(b, host, 0.002))
        and np.linalg.norm(velocity[0]) < 0.03
        and np.linalg.norm(velocity[1]) < 0.12
    )
    return dict(stable=bool(stable), max_cm=100 * drift, max_deg=angle)


def basis(parent, rel, side, frames, size):
    x, y, z = size
    if parent.startswith("wall"):
        k = int(parent[4:]) - 1
        f = yaw([90, 180, 270, 0][k])[:, 0]
        mid = np.array(
            [[x / 2, 0, z / 2], [x, y / 2, z / 2], [x / 2, y, z / 2], [0, y / 2, z / 2]]
        )[k]
        return (
            mid,
            -f,
            np.abs(np.cross(f, DOWN)),
            -DOWN,
            np.array([x if k % 2 == 0 else y, z]),
            0.0,
            [90, 180, 270, 0][k],
        )
    if parent in ("floor", "ceiling"):
        ceil = parent == "ceiling"
        return (
            np.array([x / 2, y / 2, z if ceil else 0]),
            -DOWN if ceil else DOWN,
            np.eye(3)[0],
            np.eye(3)[1],
            np.array([x, y]),
            0.0,
            0,
        )
    T, dims = frames[parent]
    angle = float(np.degrees(np.arctan2(T[1, 0], T[0, 0])))
    offset = {"front": 0, "back": 180, "left": 90, "right": -90}[side]
    if rel == "A":
        normal = yaw(angle + offset)[:, 0]
        depth, width = dims[:2] if offset % 180 == 0 else dims[1::-1]
        return (
            T[:3, 3] + normal * depth / 2 - DOWN * dims[2] / 2,
            -normal,
            np.cross(DOWN, normal),
            -DOWN,
            np.array([width, dims[2]]),
            depth,
            angle + offset,
        )
    return (
        T[:3, 3] - DOWN * dims[2],
        DOWN,
        yaw(angle)[:, 0],
        yaw(angle)[:, 1],
        dims[:2],
        dims[2],
        angle + offset,
    )


def place(asset, spec, parent, rel, side, frames, bodies, size, rng, tries=20):
    host = bodies[parent]
    mid, d, u, v, span, depth, angle = basis(parent, rel, side, frames, size)
    mode, coord, a, b = spec
    if mode == "Random":
        angle = rng.uniform(0, 360)
    T = transform()
    T[:3, :3] = yaw(angle)
    body = load(asset, T, False)
    base = pose(body)
    inv = np.linalg.inv(base) @ T
    masses = mass_points(body)
    if not masses:
        p.removeBody(body)
        return None, dict(stable=False, reason="zero mass")
    com = np.average([center(body, i) for i, _ in masses], weights=[m for _, m in masses], axis=0)
    support_size = abs(T[:3, :3]) @ asset.size
    ext = np.array([abs(u) @ support_size, abs(v) @ support_size])
    extent = abs(d) @ support_size
    base_to_edge = np.max((np.array(np.meshgrid(*box(body).T)).reshape(3, -1).T - base[:3, 3]) @ d)
    for attempt in range(tries):
        if attempt == 0 and coord == "R":
            offset = (np.array([a, b]) - 0.5) * span
        elif attempt == 0 and coord == "A":
            offset = np.array([a, b]) - np.array([mid @ u, mid @ v])
        else:
            offset = (rng.random(2) - 0.5) * np.maximum(span - ext - 0.01, 0)
        if (abs(offset) > span * 0.5).any():
            continue
        target = mid + offset[0] * u + offset[1] * v
        reset(body, transform([0, 0, -100]))
        if rel == "C":
            if extent + 0.01 >= depth:
                continue
            start = target + d * rng.uniform(0.005, depth - extent - 0.005)
            stop = target + d * (depth + 0.01)
        else:
            start = target - d * 0.12
            stop = target + d * (depth + 0.04)
        hit = p.rayTest(start, stop)[0]
        if hit[0] != host or np.dot(hit[4], -d) < 0.96:
            continue
        point = np.array(hit[3])
        if rel == "C" and (
            (point - target) @ d < extent + 0.005 or (abs(offset) + ext / 2 > span / 2).any()
        ):
            continue
        release = base.copy()
        center_at_contact = point - d * (base_to_edge + (base[:3, 3] - com) @ d)
        gap = 0.015 if rel == "C" else 0.115
        release[:3, 3] = center_at_contact + base[:3, 3] - com - d * gap
        previous = None
        for _ in range(6):
            reset(body, release)
            if p.getClosestPoints(body, host, 0):
                break
            if any(penetrates(body, other) for other in bodies.values() if other != host):
                previous = None
                break
            previous = release.copy()
            release[:3, 3] += d * 0.05
        else:
            continue
        if previous is None:
            continue
        reset(body, previous)
        info = settle(body, host, d)
        final = pose(body) @ inv
        if rel == "A" and info["stable"]:
            depth_error = max([-c[8] for c in p.getClosestPoints(body, host, 0)] + [0.0])
            final[:3, 3] -= d * (depth_error + 1.0e-6)
        p.removeBody(body)
        if rel == "C" and (
            (final[:3, 3] - target) @ d < extent - 0.003
            or (final[:3, 3] - target) @ d > depth + 0.003
        ):
            info["stable"] = False
        info.update(attempt=attempt + 1, gravity=d.tolist())
        return final, info
    p.removeBody(body)
    return None, dict(stable=False, reason="no valid release", attempt=tries)


def assemble(
    items, secondary, relations, assets, size, seed, room=None, strategy="gbop", poses=None
):
    surfaces = start(size, room)
    bodies = surfaces.copy()
    frames = {}
    records = {}
    attempts = {}
    rng = np.random.default_rng(seed)

    def add(key, asset, T, light, primary, parent=None, relation=None):
        bodies[key] = load(asset, T)
        frames[key] = (T, asset.size)
        records[key] = dict(
            asset=asset.key,
            primary=primary,
            transform=T.tolist(),
            light=light,
            parent=parent,
            relation=relation,
            frozen_joints=asset.frozen,
        )

    for o in items:
        T = transform([*o.xy, 0])
        T[:3, :3] = yaw(o.angle)
        add(o.key, o.asset, T, o.light, True)
    for parent, rel, key, side in relations:
        asset, spec, light = secondary[key]
        if parent not in bodies:
            attempts[key] = dict(stable=False, reason="support unavailable")
            continue
        if strategy == "gbop":
            T, info = place(asset, spec, parent, rel, side, frames, bodies, size, rng)
        else:
            from .baselines import direct

            replay = None if poses is None or strategy == "rule" else poses[key]
            T, info = direct(
                strategy, asset, spec, parent, rel, side, frames, bodies, size, rng, replay
            )
        info["strategy"] = strategy
        attempts[key] = info
        if T is None:
            continue
        add(key, asset, T, light, False, parent, rel)
    dynamic = {}
    for key, row in records.items():
        if row["primary"] or row["relation"] == "A":
            continue
        T = np.array(row["transform"])
        p.removeBody(bodies[key])
        b = bodies[key] = load(assets[row["asset"]], T, False)
        dynamic[key] = np.linalg.inv(pose(b)) @ T
    p.setGravity(0, 0, -9.81)
    for _ in range(240):
        p.stepSimulation()
    for key, inv in dynamic.items():
        row = records[key]
        b = bodies[key]
        row["transform"] = (pose(b) @ inv).tolist()
        if not p.getClosestPoints(b, bodies[row["parent"]], 0.002):
            attempts[key]["stable"] = False
    return records, attempts
