from itertools import combinations
from pathlib import Path
import numpy as np
import pybullet as p
from . import physics as sim
from .assets import load_assets
from .geometry import apply, box_rotate
from .idlo import grid, bfs, entrance, HEIGHT, REACH, RADIUS
from .planning import read, ROOT
from .architecture import architecture

PROXIES = read(ROOT / "configs" / "proxies.json")


def cylinder(radius, height):
    if radius <= 0 or height <= 0:
        raise ValueError("Invalid body dimensions")
    shape = p.createCollisionShape(p.GEOM_CYLINDER, radius=radius, height=height)
    return p.createMultiBody(0, shape)


def robot_body(trial):
    if "urdf" in trial:
        return p.loadURDF(str(Path(trial["urdf"]).resolve()), useFixedBase=True)
    if trial.get("proxy"):
        return sim.compound(np.asarray(PROXIES[trial["proxy"]]["boxes"], float))
    return cylinder(trial.get("radius", 0.3), trial.get("height", 1.0))


def move_robot(body, trial, pose):
    x, y, angle = pose
    height = (
        trial.get("base_z", 0)
        if "urdf" in trial or trial.get("proxy")
        else trial.get("height", 1.0) / 2
    )
    p.resetBasePositionAndOrientation(
        body, [x, y, height], p.getQuaternionFromEuler([0, 0, np.deg2rad(angle)])
    )


def follow(trial, points, obstacles):
    robot = robot_body(trial)

    def valid(pos):
        move_robot(robot, trial, pos)
        return not any(sim.penetrates(robot, b) for b in obstacles)

    try:
        pose = np.array(trial["pose"], float)
        if not valid(pose):
            raise ValueError("Robot intersects scene at start")
        for goal in points:
            delta = np.asarray(goal, float) - pose
            if delta.shape != (3,) or not np.isfinite(delta).all():
                raise ValueError("Expected [x,y,yaw_deg]")
            delta[2] = (delta[2] + 180) % 360 - 180
            steps = max(1, int(np.ceil(max(np.linalg.norm(delta[:2]) / 0.02, abs(delta[2]) / 2))))
            if steps > 10000:
                raise ValueError("Waypoint outside supported range")
            for _ in range(steps):
                candidate = pose + delta / steps
                if not valid(candidate):
                    return pose.tolist()
                pose = candidate
        return pose.tolist()
    finally:
        p.removeBody(robot)


def access(size, door, obstacles, anchors, radius):
    proxy = cylinder(radius, HEIGHT)
    points = grid(size)
    free = np.ones(points.shape[:2], bool)
    for i, j in np.ndindex(free.shape):
        pos = np.r_[points[i, j], HEIGHT / 2]
        p.resetBasePositionAndOrientation(proxy, pos, [0, 0, 0, 1])
        for body, _ in p.getOverlappingObjects(*p.getAABB(proxy)) or []:
            if body in obstacles and sim.penetrates(proxy, body):
                free[i, j] = False
                break
    p.removeBody(proxy)
    starts = (
        [entrance(size, door)] if door else [[x, y] for x in (0, size[0]) for y in (0, size[1])]
    )

    def reachable(s):
        cells = points[bfs(points, free, s)]
        return [
            k
            for k, a in anchors.items()
            if any(np.any(np.sum((cells - v) ** 2, 1) <= REACH ** 2 + 1e-10) for v in a)
        ]

    return max(map(reachable, starts), key=len)


def footprint_distance(xy, triangles):
    a = triangles[:, :, :2] - xy
    d = np.roll(a, -1, axis=1) - a
    c = a[:, :, 0] * d[:, :, 1] - a[:, :, 1] * d[:, :, 0]
    if np.any(((c >= 0).all(1) | (c <= 0).all(1)) & (abs(c.sum(1)) > 1e-12)):
        return 0.0
    t = np.clip(-(a * d).sum(2) / np.maximum((d * d).sum(2), 1e-20), 0, 1)
    return float(np.linalg.norm(a + d * t[:, :, None], axis=2).min())


def navigation(trial, bodies, triangles):
    key = trial["target"]
    b = bodies[key]
    x, y, angle = trial["pose"]
    h = trial.get("height", 1.0)
    eye = np.array([x, y, trial.get("eye", PROXIES.get(trial.get("proxy"), {}).get("eye", h))])
    center = sim.box(b).mean(0)
    ends = np.vstack([center, triangles[key].mean(1)[:: max(1, len(triangles[key]) // 256)]])
    directions = ends[:, :2] - eye[:2]
    offsets = (np.degrees(np.arctan2(directions[:, 1], directions[:, 0])) - angle + 180) % 360 - 180
    inside = np.flatnonzero(
        (abs(offsets) <= 30 + 1e-10) & (np.linalg.norm(directions, axis=1) > 1e-9)
    )
    visible = []
    if len(inside):
        hits = p.rayTestBatch([eye] * len(inside), eye + 1.001 * (ends[inside] - eye))
        visible = [float(offsets[i]) for i, hit in zip(inside, hits) if hit[0] == b]
    seen = bool(visible)
    robot = robot_body(trial)
    move_robot(robot, trial, trial["pose"])
    close = bool(p.getClosestPoints(robot, b, 2.0 + 1e-8))
    p.removeBody(robot)
    return dict(
        success=bool(seen and close),
        visible=seen,
        in_range=close,
        angle_deg=float(offsets[0]),
        visible_angle_deg=min(visible, key=abs, default=None),
        in_fov_samples=len(inside),
        visible_samples=len(visible),
        NE_m=footprint_distance(eye[:2], triangles[key]),
    )


def measure(scene, assets, radius=RADIUS, annotations=None, corners=False):
    notes = annotations or {}
    size = scene["size"]
    surfaces = sim.start(size, architecture(scene))
    bodies = {}
    outside = []
    anchors = {}
    sweeps = {}
    triangles = {}
    for k, obj in scene["objects"].items():
        a = assets[obj["asset"]]
        T = np.array(obj["transform"])
        bodies[k] = sim.load(a, T)
        parts = [(apply(v, T), f) for _, v, f in a.parts(visual=True)]
        vertices = np.vstack([v for v, f in parts])[:, :2]
        if np.any(vertices < -1e-7) or np.any(vertices > np.array(size[:2]) + 1e-7):
            outside.append(k)
        if notes.get("navigation"):
            triangles[k] = np.vstack([v[f] for v, f in parts])
        if obj["primary"] or a.joints:
            angle = float(np.degrees(np.arctan2(T[1, 0], T[0, 0])))
            _, _, points, motion = a.occupancy(angle)
            if obj["primary"]:
                anchors[k] = points + T[:2, 3]
            for name, boxes in motion.items():
                if not obj["primary"]:
                    boxes = box_rotate(a.occupancy(0)[3][name], T[:3, :3])
                sweeps[k, name] = boxes + T[:3, 3]
    pairs = [(i, j) for i, j in combinations(bodies, 2) if sim.penetrates(bodies[i], bodies[j])]
    collisions = sorted({k for pair in pairs for k in pair})
    contacts = []
    for (k, name), boxes in sweeps.items():
        for box in boxes:
            probe = sim.solid(box)
            hit = [other for other, b in bodies.items() if other != k and sim.penetrates(probe, b)]
            p.removeBody(probe)
            if hit:
                contacts.append([k, name, hit])
                break
    reachable = access(
        size,
        None if corners else scene.get("door"),
        set(bodies.values()) | {v for k, v in surfaces.items() if k != "floor"},
        anchors,
        radius,
    )
    attempts = scene.get("attempts", {})
    nav = [navigation(t, bodies, triangles) for t in notes.get("navigation", [])]
    counts = dict(
        objects=len(bodies),
        outside=len(outside),
        colliding=len(collisions),
        primary=len(anchors),
        reachable=len(reachable),
        joints=len(sweeps),
        blocked=len(contacts),
        attempts=len(attempts),
        stable=sum(int(v["stable"]) for v in attempts.values()),
    )
    return dict(
        counts=counts,
        outside=outside,
        colliding=collisions,
        pairs=pairs,
        unreachable=sorted(set(anchors) - set(reachable)),
        blocked=contacts,
        drift=[
            [a["max_cm"], a["max_deg"]]
            for a in attempts.values()
            if "max_cm" in a and "max_deg" in a
        ],
        layout_seconds=scene.get("layout_seconds"),
        single_seconds=scene.get("timing", {}).get("single_seconds"),
        navigation=nav,
    )


def restore(file, cache, root=None):
    scene = read(file)
    path = root or file.parent / scene["assets"].replace(chr(92), "/")
    assets = load_assets(Path(path), [row["asset"] for row in scene["objects"].values()], cache)
    return scene, assets
