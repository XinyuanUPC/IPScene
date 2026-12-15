import numpy as np


def panels(size, room=None):
    x, y, z = map(float, size)
    room = room or {}
    holes = {f"wall{k}": [] for k in range(1, 5)}
    door = room.get("door")
    openings = [(door, True)] if door else []
    openings.extend((w, False) for w in room.get("windows") or [])
    for spec, is_door in openings:
        wall = spec["wall"]
        length = x if wall in ("wall1", "wall3") else y
        center = length * float(spec["position"])
        width = float(spec.get("width", 0.95 if is_door else 1.2))
        sill = 0 if is_door else float(spec.get("sill", 0.9))
        height = float(spec.get("height", 2.1 if is_door else 1.2))
        if wall not in holes or not (
            0 <= center <= length and 0 <= sill < z and 0 < width < np.inf and 0 < height < np.inf
        ):
            raise ValueError(f"Invalid opening {spec}")
        holes[wall].append(
            (
                max(0, center - width / 2),
                min(length, center + width / 2),
                sill,
                min(z, sill + height),
            )
        )
    for k, (wall, gaps) in enumerate(holes.items()):
        axis = k % 2
        edge = [-0.1, x, y, -0.1][k]
        length = (x, y)[axis]
        cuts = sorted({0.0, length, *[a for r in gaps for a in r[:2]]})
        boxes = []
        for a, b in zip(cuts, cuts[1:]):
            sections = sorted((l, h) for i, j, l, h in gaps if i < b and j > a)
            bottom = 0.0
            for low, high in sections + [(z, z)]:
                if low - bottom > 1e-8 and b - a > 1e-8:
                    box = np.array([[a, edge, bottom], [b, edge + 0.1, low]])
                    boxes.append(box[:, [axis, 1 - axis, 2]])
                bottom = max(bottom, high)
        if not boxes:
            raise ValueError(f"{wall} entirely removed")
        if len(boxes) > 16:
            raise ValueError(f"Too many panels on {wall} for one Bullet compound")
        yield wall, np.array(boxes)


def architecture(scene):
    return dict(
        door=scene.get("door", scene.get("room", {}).get("door")),
        windows=scene.get("windows", scene.get("room", {}).get("windows", [])),
    )
