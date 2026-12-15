import numpy as np
import trimesh
from .architecture import panels, architecture
from .geometry import apply, transform
from .planning import write


def export(scene, assets, out):
    room = scene["size"]
    graph = trimesh.Scene()
    lights = []
    for key, record in scene["objects"].items():
        asset = assets[record["asset"]]
        T = np.array(record["transform"])
        for link, parts in asset.visual.items():
            for j, mesh in enumerate(parts):
                copy = mesh.copy().apply_scale(asset.scale)
                copy.apply_transform(T @ asset.frame(link, {}))
                graph.add_geometry(copy, node_name=f"{key}_{link}_{j}")
        if record["light"] is not None:
            lights.append(
                apply((np.array(record["light"]) - [0.5, 0.5, 0]) * asset.size, T).tolist()
            )
    for i, (_, boxes) in enumerate(panels(room, architecture(scene))):
        for j, b in enumerate(boxes):
            m = trimesh.creation.box(b[1] - b[0], transform=transform(b.mean(0)))
            m.visual.face_colors = [228, 225, 218, 255]
            graph.add_geometry(m, node_name=f"room_{i}_{j}")
    b = np.array([[0, 0, -0.06], [*room[:2], 0]])
    m = trimesh.creation.box(b[1] - b[0], transform=transform(b.mean(0)))
    m.visual.face_colors = [185, 158, 128, 255]
    graph.add_geometry(m, node_name="room_4")
    graph.apply_transform(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]]))
    graph.export(str(out / "scene.glb"))
    scene["lights"] = lights
    write(out / "scene.json", scene)
