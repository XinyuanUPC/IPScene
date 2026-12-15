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

Tested with Python 3.10 and PyBullet 3.2.7. Blender 5.1 is optional for rendering.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Quick start

Run the test with procedural URDF assets and saved-format planning data.

```bash
python main.py --demo --out runs/demo
python simulate.py runs/demo/layout_0/scene.json --drive a4 door_motion 1.0
python evaluate.py runs/demo
blender -b --factory-startup -P render.py -- runs/demo/layout_0
```

Each candidate has a `scene.json` with poses, asset references and placement logs, plus a static `scene.glb`. Keep the original assets for physics and evaluation. Blender writes `scene.blend` and `preview.png`.

Run `simulate.py` without `--drive` to list joint names and limits. Use radians for hinges and meters for sliders. Add `--gui` for PyBullet playback.

## Generate a scene

Set `IPSCENE_API_BASE` to the API root including its version path, `IPSCENE_MODEL` to a JSON-capable chat model and `IPSCENE_API_KEY` if required. For furniture images, set `IPSCENE_IMAGE_MODEL` to a model returning base64 PNG data. The client uses `/chat/completions` and `/images/generations`.

```bash
python main.py --prompt "A compact study with a reading corner" --prepare --images --out runs/study
```

For image input, replace `--prompt "..."` with `--image-only --reference room.png`. Omit `--images` if you already have assets. The first stage saves `meta.json` and optional crops in `images/<key>.png`.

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

Resume after placing the assets. Use a fresh output directory for each experiment.

```bash
python main.py --meta runs/study/meta.json --assets assets --out runs/study
python evaluate.py runs/study
```

Supply `--layout runs/study/layout.json` to replay the plan offline. Add `--edit "Move the chair to the desk"` to request an edited plan using existing assets. Use `--candidate 0` for one proposal. Ablations include `--path off`, `--path astar`, `--no-propagation`, `--no-space`, `--single-box` and `--no-idlo`.

## Evaluation

`evaluate.py` accepts a scene file or a directory of scenes. Use `--assets` to relocate assets, `--radius` to vary the proxy radius and `--corners` for the four-entrance protocol. The default `metrics.json` includes pooled OOB, OCR, ISR, JMCR, placement stability, drift and per-scene diagnostics. Layout timing covers parsing, optimization and physics. Missing observations are reported as `null`.

For HR, UR, ESR, SR and NE, pass `--annotations labels.json`. Use relative scene paths as keys. All fields are optional.

```json
{
  "layout_0/scene.json": {
    "ratings": [[8, 7, 8, true], [7, 8, 8, false]],
    "edits": [true, true, true, true, false],
    "navigation": [{"target":"a0","pose":[1.2,2.0,90],"radius":0.3,"height":1.0,"eye":0.9}]
  }
}
```

Each [rating](prompts/human.txt) records interactivity, layout rationality, aesthetics (0–10) and usability. Supply one Boolean per editing request. For [preliminary ratings](prompts/preliminary.txt), use `--preliminary study.json` with a list of records containing `model`, `input`, `variant` and `scores`. Each rater supplies overall quality, aesthetics, design, suite, spatial and physical scores (1–5) for `full`, or only overall quality for a named omission.

```bash
python navigate.py runs/demo/layout_0/scene.json --target a1 --start 2.5 0.6 90 --out runs/demo/nav.json
python evaluate.py runs/demo/layout_0/scene.json --annotations runs/demo/nav.json --out runs/demo/nav_metrics.json
```

Navigation uses a model-generated route or `--waypoints route.json` containing `{"waypoints":[[x,y,yaw_degrees], ...]}`. The kinematic replay stops before penetration. Use `--robot path/to/robot.urdf --base-z 0.2` for robot geometry or the default cylindrical proxy.
