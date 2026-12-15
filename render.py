import bpy, sys, json
from pathlib import Path
from mathutils import Vector

folder = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
data = json.loads((folder / "scene.json").read_text(encoding="utf8"))
x, y, z = data["size"]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.filepaths.save_version = 0
s = bpy.context.scene
bpy.ops.import_scene.gltf(filepath=str(folder / "scene.glb"))
exterior = "--exterior" in sys.argv
for obj in s.objects:
    if obj.name in ("room_0", "room_1") or obj.name.startswith(("room_0_", "room_1_")):
        obj.hide_render = not exterior
s.world = bpy.data.worlds.new("Day")
s.world.color = (0.52, 0.54, 0.58)
for pt in [[x * 0.25, y * 0.25, z], [x * 0.75, y * 0.7, z]]:
    bpy.ops.object.light_add(type="AREA", location=pt)
    light = bpy.context.object.data
    light.energy = x * y * 4
    light.size = max(x, y) * 0.45
for pt in data["lights"]:
    bpy.ops.object.light_add(type="POINT", location=pt)
    bpy.context.object.data.energy = 5
target = Vector((x / 2, y / 2, z * 0.38))
if exterior:
    bpy.ops.object.light_add(type="AREA", location=(-3, -4, 6))
    lamp = bpy.context.object
    lamp.data.energy = 700
    lamp.data.size = 6
    lamp.rotation_euler = (target - lamp.location).to_track_quat("-Z", "Y").to_euler()
bpy.ops.object.camera_add(location=target + Vector((-6, -8, 4) if exterior else (4, -7, 6)))
cam = s.camera = bpy.context.object
cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
cam.data.type = "ORTHO"
cam.data.ortho_scale = max(x, y) * 1.55
s.render.engine = "CYCLES"
s.view_settings.view_transform = "AgX"
s.view_settings.look = "AgX - Medium High Contrast"
s.cycles.samples = 12
s.render.resolution_x = 1280
s.render.resolution_y = 1024
s.render.resolution_percentage = 100
s.render.filepath = "//exterior.png" if exterior else "//preview.png"
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(
    filepath=str(folder / ("exterior.blend" if exterior else "scene.blend")), compress=True
)
bpy.ops.render.render(write_still=True)
