# IPScene: Interaction-Driven Physical 3D Indoor Scene Generation

Xinyuan Chen<sup>1</sup>, Mingwen Shao<sup>2,1,*</sup>, Qiao Zhang<sup>1</sup>, Xiang Lv<sup>1</sup>, Chang Liu<sup>3</sup>, Lingzhuang Meng<sup>4</sup>, Qinglin Zhan<sup>1</sup>

<sup>1</sup> China University of Petroleum (East China)  
<sup>2</sup> Shenzhen University of Advanced Technology  
<sup>3</sup> Fudan University  
<sup>4</sup> Qingdao University of Science and Technology  
<sup>*</sup> Corresponding author

This work has been submitted to *IEEE Transactions on Circuits and Systems for Video Technology (TCSVT)*.

## Progress

- [x] Text and image input, furniture image preparation and structured layout planning
- [x] Physical asset import, interaction-driven layout optimization (IDLO) and gravity-based object placement (GBOP)
- [x] Scene export, Blender rendering, layout editing and waypoint replay
- [x] Support quantitative evaluation, ablation studies, and application experiments
- [ ] Integrate physics-aware asset generation into the overall pipeline (under development)
- [ ] Retrieval from the PartNet-Mobility and ArtiVerse simulation datasets
- [ ] Deploy the Large-Scale Physical Indoor Scene Synthesis Engine and publicly release the generated dataset

## Installation

Use Python 3.10 and PyBullet 3.2.7. Blender 5.1 is optional for rendering.

```bash
python -m pip install -r requirements.txt
```

## Quick start

Generate a furnished room using the built-in example and open a cabinet door. The final command renders the first layout in Blender.

```bash
python main.py --demo --out runs/demo
python simulate.py runs/demo/layout_0/scene.json --drive a4 door_motion 1.0
blender -b --factory-startup -P render.py -- runs/demo/layout_0
```

Use `--workers` to control how many layouts IPScene optimizes in parallel. Set `--workers 1` for sequential execution.

Each candidate has a `scene.json` with poses, asset references and placement logs, plus a static `scene.glb`. Keep the original assets for physics and evaluation. Blender writes `scene.blend` and `preview.png`. Append `--exterior` after the layout directory to render all four walls with their door and window openings.

For scene metrics and benchmark commands, see the [evaluation guide](evaluation/README.md).

Run `simulate.py` without `--drive` to list joint names and limits. Use radians for hinges and meters for sliders. Add `--gui` for PyBullet playback.

## Generate a scene

Set `IPSCENE_API_BASE` to the API root including its version path, `IPSCENE_MODEL` to a JSON-capable chat model and `IPSCENE_API_KEY` if required. For furniture images, set `IPSCENE_IMAGE_MODEL` to a model returning base64 PNG data. The client uses `/chat/completions` and `/images/generations`.

```bash
python main.py --prompt "A compact study with a reading corner" --prepare --images --out runs/study
```

For image input, replace `--prompt "..."` with `--image-only --reference room.png`. Omit `--images` if you already have assets. The first stage saves `meta.json` and optional crops in `images/<key>.png`.

In `meta.json`, specify the wall and center position of each door or window. The position is a fraction of the wall length measured from the lower coordinate. Set `width`, `height` and the window sill elevation (`sill`) in meters. The exported geometry and the physics simulation use the same openings.

### Physical assets

Run PhysX-3D, Phys-X-Anything or TRELLIS externally. Put each generated asset in **`assets/<key>/`**, matching the exact `key` in `meta.json`. Repeated instances can share a folder.

```text
assets/
  cabinet01/
    basic.urdf
    basic_info.json
    objs/
      ...
  vase01/
    sample.glb
    asset.json
```

- For articulated objects, supply `basic.urdf` with relative mesh paths, valid joint axes and limits, and a closed pose at zero. Keep mesh, material and texture files together. Include collision geometry and inertial data where possible. Missing collision shapes fall back to visuals, which Bullet may convexify. Unbounded floating links remain at their rest transforms and are listed in `frozen_joints`.
- For rigid objects, supply `sample.glb`, `<key>.glb` or `model.obj`. GLB uses Y up by default. OBJ and URDF use Z up. After conversion, +X faces forward.
- Optional `asset.json` fields include `urdf` or `mesh` for custom filenames, `up` for rigid meshes, `yaw` in degrees about Z, `description`, `friction`, `mass` in kg for rigid objects and `fixed` for immovable furniture.
- Use meters. For other scales, provide `{"size_m":[0.45,0.8,1.8],"yaw":90}` or the generator's `basic_info.json` with `"dimension":"45*80*180"` in centimeters. The longest dimension sets a uniform scale. Explicit `scale` takes precedence. To estimate missing rigid metadata from crops, add `--infer-rigid runs/study/images`. This writes new `asset.json` files.

Resume scene generation after placing the assets. Keep `meta.timing.json` alongside `meta.json` to include the first planning stage in the runtime.

```bash
python main.py --meta runs/study/meta.json --assets assets --out runs/study
```

For retrieval from a local asset library, add `--catalog catalog.json`. Each entry in the JSON array specifies an asset folder `key`, a `category` and a `description`.

Use `--count 1` to request a single layout or `--candidate 0` to select the first proposal from a batch. To edit a saved layout, give the new scene its own output directory.

```bash
python main.py --meta runs/study/meta.json --layout runs/study/layout.json --assets assets --edit "Move the chair to the desk" --out runs/edited
```
