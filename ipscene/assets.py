from pathlib import Path
from copy import deepcopy
import json, re
import xml.etree.ElementTree as ET
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from .geometry import bounds, transform, apply, yaw, decompose


def numbers(s):
    return np.fromstring(s, sep=" ")


def origin(e):
    o = e.find("origin")
    if o is None:
        return np.eye(4)
    return transform(
        numbers(o.get("xyz", "0 0 0")),
        Rotation.from_euler("xyz", numbers(o.get("rpy", "0 0 0"))).as_quat(),
    )


def geometry(e):
    g = e.find("geometry")[0]
    if g.tag == "box":
        m = trimesh.creation.box(numbers(g.get("size")))
    elif g.tag == "sphere":
        m = trimesh.creation.icosphere(radius=float(g.get("radius")))
    elif g.tag == "cylinder":
        m = trimesh.creation.cylinder(float(g.get("radius")), float(g.get("length")))
    elif g.tag == "mesh":
        m = trimesh.load_scene(g.get("filename"), process=False).to_geometry()
        m.apply_scale(numbers(g.get("scale", "1 1 1")))
    else:
        raise ValueError(g.tag)
    color = e.find("material/color")
    if color is not None:
        m.visual.face_colors = (numbers(color.get("rgba")) * 255).astype("uint8")
    return m.apply_transform(origin(e))


def rigid(path, folder, meta):
    mesh = trimesh.load_scene(path, process=False).to_geometry()
    if meta.get("up", "Y" if path.suffix.lower() in (".glb", ".gltf") else "Z") == "Y":
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    obj = folder / "rigid.obj"
    mesh.export(str(obj))
    robot = ET.Element("robot", name="rigid")
    link = ET.SubElement(robot, "link", name="root")
    inert = ET.SubElement(link, "inertial")
    ET.SubElement(inert, "mass", value=str(meta.get("mass", 1)))
    ext = mesh.extents
    target = meta.get("size_m")
    factor = meta.get("scale", max(target) / max(ext) if target else 1.0)
    sq = (ext * factor) ** 2
    inertia = (sq.sum() - sq) * float(meta.get("mass", 1)) / 12
    ET.SubElement(
        inert,
        "inertia",
        ixx=str(inertia[0]),
        iyy=str(inertia[1]),
        izz=str(inertia[2]),
        ixy="0",
        ixz="0",
        iyz="0",
    )
    ET.SubElement(
        ET.SubElement(ET.SubElement(link, "visual"), "geometry"), "mesh", filename=str(obj)
    )
    return robot


class Asset:
    def __init__(self, folder, cache):
        self.key = folder.name
        out = cache / self.key
        out.mkdir(exist_ok=True, parents=True)
        meta = {}
        for name in ["basic_info.json", "asset.json"]:
            if (folder / name).exists():
                meta.update(json.loads((folder / name).read_text(encoding="utf-8-sig")))
        path = folder / meta.get("urdf", "basic.urdf")
        if path.exists():
            robot = ET.parse(path).getroot()
            base = path.parent
        else:
            source = next(
                (
                    folder / k
                    for k in [meta.get("mesh", ""), self.key + ".glb", "sample.glb", "model.obj"]
                    if (folder / k).is_file()
                ),
                None,
            )
            if not source:
                raise FileNotFoundError(path)
            robot = rigid(source, out, meta)
            base = folder
        for m in robot.iter("mesh"):
            f = (base / m.get("filename").removeprefix("package://")).resolve()
            if not f.is_file():
                raise FileNotFoundError(f)
            m.set("filename", f.as_posix())
        self.urdf = out / "model.urdf"
        self.meshes = {}
        self.visual = {}
        for link in robot.findall("link"):
            if not link.findall("collision"):
                for v in link.findall("visual"):
                    c = deepcopy(v)
                    c.tag = "collision"
                    link.append(c)
            k = link.get("name")
            self.meshes[k] = [geometry(c) for c in link.findall("collision")]
            self.visual[k] = [geometry(c) for c in link.findall("visual")] or self.meshes[k]
        paths = {}
        for m in robot.iter("mesh"):
            src = m.get("filename")
            if src not in paths:
                paths[src] = f"geometry_{len(paths)}.obj"
                mesh = trimesh.load_scene(src, process=False).to_geometry()
                (out / paths[src]).write_text(
                    trimesh.exchange.obj.export_obj(
                        mesh, include_texture=False, include_normals=False
                    ),
                    encoding="utf8",
                )
            m.set("filename", paths[src])
        self.frozen = []
        for joint in robot.findall("joint"):
            if joint.get("type") == "floating":
                self.frozen.append(joint.get("name"))
                joint.set("type", "fixed")
        ET.ElementTree(robot).write(self.urdf, encoding="utf-8")
        self.joints = {}
        for j in robot.findall("joint"):
            key = j.find("child").get("link")
            axis = j.find("axis")
            axis = numbers(axis.get("xyz")) if axis is not None else np.array([1.0, 0, 0])
            kind = j.get("type")
            if kind not in ("fixed", "prismatic", "revolute", "continuous"):
                raise ValueError(kind)
            limit = j.find("limit")
            span = (
                (-np.pi, np.pi)
                if kind == "continuous"
                else (0.0, 0.0)
                if kind == "fixed"
                else (float(limit.get("lower")), float(limit.get("upper")))
            )
            self.joints[key] = (
                j.get("name"),
                j.find("parent").get("link"),
                origin(j),
                kind,
                axis / max(np.linalg.norm(axis), 1e-10),
                span,
            )
        self.scale = 1.0
        self.T = np.eye(4)
        self.T[:3, :3] = yaw(meta.get("yaw", 0))
        v = np.vstack([v for _, v, f in self.parts()])
        lo, hi = bounds(v)
        size = meta.get("size_m")
        if size is None and "dimension" in meta:
            dims = meta["dimension"]
            size = (
                np.array(
                    [float(x) for x in re.split("[*x×]", dims)] if isinstance(dims, str) else dims
                )
                / 100
            )
        self.scale = float(meta.get("scale", max(size) / max(hi - lo) if size is not None else 1.0))
        if self.scale <= 0:
            raise ValueError("Invalid scale")
        self.size = (hi - lo) * self.scale
        self.T[:3, 3] = -np.r_[(hi[:2] + lo[:2]) / 2, lo[2]] * self.scale
        self.meta = meta
        self.fixed = bool(meta.get("fixed", False))
        self.data = {}

    def frame(self, link, state):
        if link not in self.joints:
            return self.T
        name, parent, t, kind, axis, limits = self.joints[link]
        val = state.get(name, 0)
        motion = np.eye(4)
        if kind == "prismatic":
            motion[:3, 3] = axis * val
        elif kind != "fixed":
            motion[:3, :3] = Rotation.from_rotvec(axis * val).as_matrix()
        local = t @ motion
        local[:3, 3] *= self.scale
        return self.frame(parent, state) @ local

    def parts(self, visual=False):
        for k, meshes in (self.visual if visual else self.meshes).items():
            for mesh in meshes:
                yield k, apply(mesh.vertices * self.scale, self.frame(k, {})), mesh.faces

    def occupancy(self, angle):
        if angle in self.data:
            return self.data[angle]
        R = yaw(angle)
        meshes = [(v @ R.T, f) for k, v, f in self.parts()]
        geo = bounds(np.vstack([v for v, f in meshes]))
        anchors = []
        motions = {}
        for child, (name, parent, t, kind, axis, (low, high)) in self.joints.items():
            if kind == "fixed" or high <= low:
                continue
            links = {child}
            for _ in self.joints:
                links.update([k for k, j in self.joints.items() if j[1] in links])
            shapes = [(k, m.vertices * self.scale) for k in links for m in self.meshes[k]]
            if not shapes:
                continue

            def shape(q):
                return np.vstack([apply(v, self.frame(k, {name: q})) for k, v in shapes]) @ R.T

            home = shape(0)
            anchors.append(bounds(home).mean(0)[:2])
            if kind == "prismatic":
                boxes = [bounds(np.vstack([shape(low), shape(high)]))]
            else:
                pivot = apply(t[:3, 3] * self.scale, self.frame(parent, {})) @ R.T
                radius = np.linalg.norm(home - pivot, axis=1).max()
                n = max(1, int(np.ceil((high - low) / np.deg2rad(5))))
                margin = radius * (1 - np.cos((high - low) / (2 * n)))
                seq = [bounds(shape(q)) for q in np.linspace(low, high, n + 1)]
                boxes = [
                    np.stack([np.minimum(a[0], b[0]) - margin, np.maximum(a[1], b[1]) + margin])
                    for a, b in zip(seq, seq[1:])
                ]
            motions[name] = np.array(boxes)
        if not anchors:
            c = geo.mean(0)[:2]
            anchors = [
                np.where(np.arange(2) == axis, edge[:2], c) for axis in (0, 1) for edge in geo
            ]
        dual = decompose(meshes, [b for motion in motions.values() for b in motion])
        self.data[angle] = (geo, dual, np.array(anchors), motions)
        return self.data[angle]


def load_assets(root, keys, cache):
    result = {}
    for key in sorted(set(keys)):
        if not key or Path(key).name != key or key in (".", ".."):
            raise ValueError(key)
        result[key] = Asset((root / key).resolve(), cache.resolve())
    return result


def restore(file, cache, root=None):
    from .planning import read

    scene = read(file)
    path = root or file.parent / scene["assets"].replace(chr(92), "/")
    assets = load_assets(Path(path), [row["asset"] for row in scene["objects"].values()], cache)
    return scene, assets
