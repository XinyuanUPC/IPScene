import xml.etree.ElementTree as ET
import json


def numbers(values):
    return " ".join(str(x) for x in values)


def write_asset(folder, key, parts, joints=()):
    directory = folder / key
    directory.mkdir(parents=True, exist_ok=True)
    root = ET.Element("robot", name=key)

    def link(name, shapes):
        node = ET.SubElement(root, "link", name=name)
        inert = ET.SubElement(node, "inertial")
        ET.SubElement(inert, "mass", value="1")
        ET.SubElement(
            inert, "inertia", ixx="0.01", iyy="0.01", izz="0.01", ixy="0", ixz="0", iyz="0"
        )
        for i, (pos, size, color) in enumerate(shapes):
            for tag in ["visual", "collision"]:
                e = ET.SubElement(node, tag)
                ET.SubElement(e, "origin", xyz=numbers(pos))
                ET.SubElement(ET.SubElement(e, "geometry"), "box", size=numbers(size))
                if tag == "visual":
                    rgb = [int(color[k : k + 2], 16) / 255 for k in (0, 2, 4)]
                    ET.SubElement(
                        ET.SubElement(e, "material", name=name + str(i)),
                        "color",
                        rgba=numbers(rgb + [1]),
                    )

    link("base", parts)
    for kind, name, origin, axis, limit, shapes in joints:
        link(name, shapes)
        j = ET.SubElement(root, "joint", name=name + "_motion", type=kind)
        ET.SubElement(j, "parent", link="base")
        ET.SubElement(j, "child", link=name)
        ET.SubElement(j, "origin", xyz=numbers(origin))
        ET.SubElement(j, "axis", xyz=numbers(axis))
        ET.SubElement(j, "limit", lower="0", upper=str(limit), effort="50", velocity="1")
    ET.ElementTree(root).write(directory / "basic.urdf", encoding="utf-8")


def make(root):
    folder = root / "assets"
    wood = "bb8556"
    teal = "427676"
    ash = "e2c69a"

    def table(w, d, h):
        return [((0, 0, h / 2 - 0.04), (w, d, 0.08), wood)] + [
            ((i * (w / 2 - 0.06), j * (d / 2 - 0.06), -0.04), (0.07, 0.07, h - 0.08), ash)
            for i in (-1, 1)
            for j in (-1, 1)
        ]

    write_asset(folder, "desk", table(0.75, 1.55, 0.78))
    write_asset(folder, "coffee", table(0.55, 1.1, 0.46))
    write_asset(
        folder,
        "chair",
        [((0, 0, -0.18), (0.55, 0.54, 0.46), teal), ((-0.23, 0, 0.24), (0.09, 0.54, 0.38), teal)],
    )
    write_asset(
        folder,
        "sofa",
        [((0, 0, -0.18), (0.88, 2.1, 0.48), teal), ((-0.36, 0, 0.24), (0.16, 2.1, 0.36), teal)]
        + [((0, i * 0.97, 0.14), (0.88, 0.16, 0.16), teal) for i in [-1, 1]],
    )
    carcass = (
        [((-0.21, 0, 0), (0.06, 1, 1.8), wood)]
        + [((0, y, 0), (0.48, 0.06, 1.8), wood) for y in (-0.47, 0.47)]
        + [((0, 0, z), (0.48, 0.88, 0.06), ash) for z in (-0.87, -0.3, 0.3, 0.87)]
    )
    write_asset(folder, "shelf", carcass)
    write_asset(
        folder,
        "cabinet",
        carcass,
        [
            (
                "revolute",
                "door",
                (0.265, 0.44, 0),
                (0, 0, 1),
                1.57,
                [((0, -0.44, 0), (0.04, 0.88, 1.68), "b66e49")],
            )
        ],
    )
    write_asset(
        folder,
        "drawer",
        [((0, 0, 0), (0.5, 0.65, 0.68), wood)],
        [
            (
                "prismatic",
                "tray",
                (0.28, 0, 0.05),
                (1, 0, 0),
                0.36,
                [((0, 0, 0), (0.05, 0.56, 0.23), ash)],
            )
        ],
    )
    for key, size, color in [
        ("book", (0.21, 0.16, 0.04), "953c36"),
        ("box", (0.2, 0.22, 0.19), "deaf57"),
        ("art", (0.04, 0.74, 0.55), "558e9c"),
        ("lamp", (0.16, 0.16, 0.30), "f5c162"),
    ]:
        write_asset(folder, key, [((0, 0, 0), size, color)])
    meta = dict(
        room_type="study lounge",
        walls=[dict(length=x, height=2.8) for x in (5.4, 4.2, 5.4, 4.2)],
        door=dict(wall="wall1", position=0.45),
        windows=[dict(wall="wall4", position=0.64, width=1.4, height=1.05, sill=1.1)],
        constraints=[],
    )
    keys = ["desk", "chair", "sofa", "coffee", "cabinet", "shelf", "drawer"]
    small = ["book", "book", "box", "art", "lamp"]
    for field, names in [("primary", keys), ("secondary", small)]:
        meta[field] = [dict(key=k, category=k, description="Demo " + k) for k in names]
    (root / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def layout(assets, meta):
    def token(idx, key):
        return "|".join([idx, key, key, *[f"{v:.5f}" for v in assets[key].size]])

    result = dict(Size="None", Pr=[], Se=[], Re=[])
    for i, tail in enumerate(
        [
            "Fixed|R|0.5|0.5|0",
            "Fixed|R|0.5|0.5|0",
            "Fixed|R|0.5|0.5|0",
            "FixedW|R|0.46|0.62|0",
            "Fixed|R|0.62|0.78|1",
        ]
    ):
        result["Se"].append(token(f"b{i}", meta["secondary"][i]["key"]) + "|" + tail)
    for t in [0, 0.12, -0.14, 0.24, -0.24]:
        rows = [
            (0.38, 3 + t, 0, 1, 1),
            (1.0, 3 + t, 180, 1, 0),
            (4.95, 1.85 + t, 180, 2, 1),
            (4.05, 1.85 + t, 0, 2, 0),
            (1.3, 3.9, 270, 0, 1),
            (3.95, 3.9, 270, 0, 1),
            (1.24, 0.34, 90, 0, 1),
        ]
        if t < 0:
            rows = [(5.4 - x, y, (180 - angle) % 360, sid, wall) for x, y, angle, sid, wall in rows]
        if abs(t) > 0.2:
            rows[4], rows[5] = rows[5], rows[4]
        result["Pr"].append(
            [
                token(f"a{i}", meta["primary"][i]["key"]) + "|" + "|".join(map(str, row)) + "|0|0"
                for i, row in enumerate(rows)
            ]
        )
        result["Re"].append(
            "a0|S|b0#front$b0|S|b1#front$a5|C|b2#front$wall3|A|b3#front$a0|S|b4#front"
        )
    return result
