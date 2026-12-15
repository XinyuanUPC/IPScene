# Evaluation and experiments

The [experiment settings](configs/tables.json) specify the methods, metrics and candidate counts for each table. The [CSV schedules](trials/) define input IDs, grouping and seeds. They follow the sample counts and pairing rules in the paper. The original scene inputs, model predictions and human ratings are not included. The [navigation proxies](configs/proxies.json) use configurable collision geometry.

## Running experiments

```bash
python benchmark.py all --inputs inputs --out runs/evaluation
python benchmark.py comparison --inputs inputs --live --out runs/comparison
```

Use a fresh output directory for each run. Each experiment writes a summary and detailed records under its own name. Use `--manifests DIRECTORY` to supply custom CSV files with the same columns.

## Experiments

Replace `all` with one of the names below to run an individual experiment.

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

## Input contract

- Each scene uses `inputs/<id>/meta.json`, `layout.json` and `assets/` following the [README](README.md). Use the candidate count in the configuration. Supply identical plans across matched variants. Use `--workers` to control candidate parallelism.
- For tables III and IV, `--live` reads `prompt.txt` and optionally `catalog.json` per scene. Set `IPSCENE_MODEL` to the desired deployment. A catalog is an array of objects with `key`, `category` and `description`. Retrieval filters by category, prefers an exact key and ranks remaining options by word overlap. Without a catalog, provide folders matching the planned keys. The command `python main.py --prompt "A compact bedroom" --catalog catalog.json --assets assets --count 1` runs the same timing path. When replaying a stored plan, the single-layout runtime is unavailable.
- Add `--external` to include previously generated baseline outputs under `inputs/<id>/<method>/scene.json` with resolvable assets and the same scene schema. Third-party generators must be run separately. External timing requires a compatible `timing.single_seconds` record.
- Table V uses an additional `basic.json` layout for the two basic-prompt variants. With `--live`, a missing basic plan is generated once. Its primary poses replace those in the shared plan. The other fields are preserved.
- Table VII reads `inputs/placement/assets/<support_or_item_id>/`. Use `--live` for direct predictions and up to two visual revisions. The initial prediction is shared. For offline replay, `inputs/placement/predictions.json` maps each placement ID to a list of one to three records such as `[{"xyz":[2,2,0.8],"yaw_deg":0}]`. Coordinates are bottom centers in world meters. Rule placement starts at the nominal support surface. All strategies undergo the same settling and drift measurement. The logged predictions can be reused. For an individual scene, use `main.py --placement gbop|rule|llm|llm-star` with normal input arguments. Optional `--poses` maps secondary IDs to prediction lists.
- Table VIII reads `edited.json` or, under `--live`, a missing edited plan is generated once from five strings in `edits.json`.
- Table IX reads `trial.json` with a shared `target` object ID and `start` in [x, y, yaw degrees]. Offline `routes` are indexed by `off` or `on`, model name, then proxy name. Each value is a list of waypoints. For live planning set `IPSCENE_GPT_MODEL` and `IPSCENE_QWEN_MODEL` to deployment IDs on the configured endpoint. The two proxies use rigid compound collision geometry for kinematic replay.
- Human and editing judgments are optional. Per-scene `labels.json` maps variant names to zero-based candidate keys, then to the [annotation fields](README.md#evaluation), for example `{"IPScene":{"0":{"ratings":[[8,7,8,true],[7,8,8,false]]}}}`. Unobserved measures are null. Rater assignment generates no scores.
