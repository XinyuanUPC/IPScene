# Evaluation and experiments

Run the commands below from the repository root after [installing IPScene](../README.md#installation). Input and output paths are relative to your current working directory. IPScene locates the bundled configurations and trial lists automatically.

## Evaluate a scene or a batch

Use the layouts generated in the [quick start](../README.md#quick-start).

```bash
python evaluation/evaluate.py runs/demo
python evaluation/evaluate.py runs/demo/layout_0/scene.json --out runs/demo/layout_0/metrics.json
```

From inside `evaluation/`, the equivalent batch command is `python evaluate.py ../runs/demo`.

`evaluate.py` accepts a scene file or a directory of scenes. Use `--assets` to relocate assets, `--radius` to vary the proxy radius and `--corners` for the four-entrance protocol. The default `metrics.json` includes pooled OOB, OCR, ISR, JMCR, placement stability, drift and per-scene diagnostics. Missing observations are reported as `null`.

For a single model-generated layout, `single_seconds` includes both planning stages, asset retrieval and loading, IDLO, GBOP and scene export. It excludes asset generation, rendering and evaluation. For parallel runs, `timing.json` reports total batch time and average time per output.

## Human ratings and editing

Pass `--annotations labels.json` to compute HR and UR from human ratings, ESR from editing judgments, and SR and NE from final robot poses. Use scene paths relative to the input directory as keys. For a single input file, use `scene.json` as the key. Include only the fields available for each scene. For example, save the following as `labels.json`.

```json
{
  "layout_0/scene.json": {
    "ratings": [[8, 7, 8, true], [7, 8, 8, false]],
    "edits": [true, true, true, true, false],
    "navigation": [{"target":"a0","pose":[1.2,2.0,90],"radius":0.3,"height":1.0,"eye":0.9}]
  }
}
```

```bash
python evaluation/evaluate.py runs/demo --annotations labels.json --out runs/demo/annotated_metrics.json
```

Each [rating](prompts/human.txt) records interactivity, layout rationality, aesthetics (0–10) and usability. Supply one Boolean per editing request. For [preliminary ratings](prompts/preliminary.txt), use `--preliminary study.json` with a list of records containing `model`, `input`, `variant` and `scores`. Each rater supplies overall quality, aesthetics, design, suite, spatial and physical scores (1–5) for `full`, or only overall quality for a named omission.

## Navigation

To plan and evaluate a route to object `a1`, specify the starting position in meters and the heading in degrees.

```bash
python evaluation/navigate.py runs/demo/layout_0/scene.json --target a1 --start 2.5 0.6 90 --proxy humanoid --out runs/demo/nav.json
python evaluation/evaluate.py runs/demo/layout_0/scene.json --annotations runs/demo/nav.json --out runs/demo/nav_metrics.json
```

Configure the [model API](../README.md#generate-a-scene) for route planning. Choose `--proxy humanoid`, `--proxy robot_dog` or a custom `--robot path/to/robot.urdf --base-z 0.2`. To replay a saved route, pass `--waypoints route.json` with a `waypoints` array of `[x, y, yaw_degrees]` triples.

## Ablation studies and application experiments

The [experiment settings](configs/tables.json) specify the methods, metrics and candidate counts for each table. The [CSV schedules](trials/) define input IDs, grouping and seeds. They follow the sample counts and pairing rules in the paper. The original scene inputs, model predictions and human ratings are not included. The [navigation proxies](configs/proxies.json) use configurable collision geometry.

Prepare the input files listed below under `inputs/`. Use the IDs in the corresponding CSV. Run the full suite with saved predictions or choose an individual experiment.

```bash
python evaluation/benchmark.py all --inputs inputs --out runs/evaluation
python evaluation/benchmark.py comparison --inputs inputs --live --out runs/comparison
python evaluation/benchmark.py ablation --inputs inputs --out runs/layout_ablation
python evaluation/benchmark.py navigation --inputs inputs --out runs/navigation
```

Use a fresh output directory for each run. Each experiment writes `summary.json` and detailed records in its own subdirectory. Use `--manifests DIRECTORY` to supply custom CSV files with the same columns. Add `--live` to request model predictions for supported experiments.

| Table | Experiment | Manifest | Inputs and variants |
|---|---|---|---|
| I | radius | ablation.csv | 80 inputs × 5 candidates, evaluated at 0.29, 0.32, 0.35 and 0.38 m |
| II | raters | ratings.csv | 180 preliminary assignments and a 260-layout main assignment block. Repeat blocks per method or extend the CSV for additional layouts. |
| III | comparison | comparison.csv | 260 text inputs, one output per method. Use `--live` for timing. |
| IV | physcene | physcene.csv | 60 additional living or living-dining rooms |
| V | ablation | ablation.csv | Basic and structured initializations, IDLO, cumulative constraints, space and path |
| VI | paths | ablation.csv | Straight and A* routes, each with propagation disabled and enabled |
| VII | placement | placement.csv | Four policies on the same 1,000 tasks in groups of 2–10 |
| VIII | editing | editing.csv | 40 scenes, five edits each, shared edited plan with and without IDLO |
| IX | navigation | navigation.csv | 40 paired scenes × 2 path settings × 2 model slots × 2 proxies |

### Input files

- Each scene uses `inputs/<id>/meta.json`, `layout.json` and `assets/` as described in the [scene generation guide](../README.md#generate-a-scene). Use the candidate count in the configuration. Supply identical plans across matched variants. Use `--workers` to control candidate parallelism.
- For tables III and IV, `--live` reads `prompt.txt` and optionally `catalog.json` per scene. Set `IPSCENE_MODEL` to the desired deployment. A catalog is an array of objects with `key`, `category` and `description`. Retrieval filters by category, prefers an exact key and ranks remaining options by word overlap. Without a catalog, provide folders matching the planned keys. The command `python main.py --prompt "A compact bedroom" --catalog catalog.json --assets assets --count 1` runs the same timing path. When replaying a stored plan, the single-layout runtime is unavailable.
- Add `--external` to include previously generated baseline outputs under `inputs/<id>/<method>/scene.json` with resolvable assets and the same scene schema. Third-party generators must be run separately. External timing requires a compatible `timing.single_seconds` record.
- Table V uses an additional `basic.json` layout for the two basic-prompt variants. With `--live`, a missing basic plan is generated once. Its primary poses replace those in the shared plan. The other fields are preserved.
- Table VII reads `inputs/placement/assets/<support_or_item_id>/`. Use `--live` for direct predictions and up to two visual revisions. The initial prediction is shared. For offline replay, `inputs/placement/predictions.json` maps each placement ID to a list of one to three records such as `[{"xyz":[2,2,0.8],"yaw_deg":0}]`. Coordinates are bottom centers in world meters. Rule placement starts at the nominal support surface. All strategies undergo the same settling and drift measurement. The logged predictions can be reused. For individual scenes, `--poses` maps secondary object IDs to prediction lists.
- Table VIII reads `edited.json` or, under `--live`, a missing edited plan is generated once from five strings in `edits.json`.
- Table IX reads `trial.json` with a shared `target` object ID and `start` in [x, y, yaw degrees]. Offline `routes` are indexed by `off` or `on`, model name, then proxy name. Each value is a list of waypoints. For live planning set `IPSCENE_GPT_MODEL` and `IPSCENE_QWEN_MODEL` to deployment IDs on the configured endpoint. The two proxies use rigid compound collision geometry for kinematic replay.
- Human and editing judgments are optional. Per-scene `labels.json` maps variant names to zero-based candidate keys, then to the [annotation fields](#human-ratings-and-editing), for example `{"IPScene":{"0":{"ratings":[[8,7,8,true],[7,8,8,false]]}}}`. Unobserved measures are null. Rater assignment generates no scores.

### Individual runs

Use `--path off`, `--path astar`, `--no-propagation`, `--no-space`, `--single-box` or `--no-idlo` with `main.py` to vary layout optimization. Select the placement strategy with `--placement gbop`, `--placement rule`, `--placement llm` or `--placement llm-star`.

```bash
python main.py --meta runs/demo/meta.json --layout runs/demo/layout.json --assets runs/demo/assets --path off --out runs/no_path
```
