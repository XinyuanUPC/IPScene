import csv, json, tempfile, random
from pathlib import Path
from collections import defaultdict
from types import SimpleNamespace
import numpy as np
import pybullet as p
from ipscene import physics, demo
from ipscene.assets import load_assets
from ipscene.planning import read, write, chat
from . import ROOT
from .aggregation import mean, rate

TABLES = read(ROOT / "configs" / "tables.json")


def manifest(config, folder=None):
    path = (folder or ROOT / "trials") / (config["manifest"] + ".csv")
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows or len(set(r["id"] for r in rows)) != len(rows):
        raise ValueError(path)
    return rows


def assignments(rows, out, config):
    order = list(rows)
    random.Random(2026).shuffle(order)
    for row in order:
        study = config[row["study"]]
        if (
            int(row["raters"]) != study["per_group"]
            or not 1 <= int(row["group"]) <= study["groups"]
        ):
            raise ValueError(row)
        base = (int(row["group"]) - 1) * study["per_group"]
        row["assigned"] = [
            row["study"] + "_" + str(base + i + 1) for i in range(study["per_group"])
        ]
    write(out / "assignments.json", order)
    return {
        name: {**config[name], "layouts": sum(r["study"] == name for r in rows)}
        for name in ("preliminary", "main")
    }


def initial(meta, layout, fixture):
    from copy import deepcopy

    result = deepcopy(layout)
    objects = [[r.split("|")[0], r.split("|")[2]] for r in layout["Pr"][0]]
    if fixture:
        samples = [
            {k: [1.0 + i * 0.55, 2.0, 0] for i, (k, _) in enumerate(objects)} for _ in layout["Pr"]
        ]
    else:
        samples = chat(
            "Generate reasonable layout positions for primary furniture. Return JSON with layouts, one mapping from object ID to [x_m,y_m,yaw_deg] per proposal. Use +X as forward, southwest origin.",
            json.dumps(
                dict(
                    room=meta["room_type"],
                    walls=meta["walls"],
                    objects=objects,
                    count=len(layout["Pr"]),
                )
            ),
        )["layouts"]
    if len(samples) != len(layout["Pr"]):
        raise ValueError("Basic layout count mismatch")
    for rows, sample in zip(result["Pr"], samples):
        for i, row in enumerate(rows):
            fields = row.split("|")
            fields[6:9] = map(str, sample[fields[0]])
            rows[i] = "|".join(fields)
    return result


def make_fixture(root, n, seed=2026):
    root.mkdir(parents=True, exist_ok=True)
    meta = demo.make(root)
    rng = random.Random(seed)
    with tempfile.TemporaryDirectory() as tmp:
        assets = load_assets(
            root / "assets", [r["key"] for r in meta["primary"] + meta["secondary"]], Path(tmp)
        )
        plan = demo.layout(assets, meta)
    for k in ["Pr", "Re"]:
        plan[k] = plan[k][:n]
    for proposal in plan["Pr"]:
        for i, s in enumerate(proposal):
            parts = s.split("|")
            if i in (0, 2):
                shift = rng.uniform(-0.12, 0.12)
            if i < 4:
                parts[7] = str(round(float(parts[7]) + shift, 3))
            proposal[i] = "|".join(parts)
    write(root / "layout.json", plan)
    edited = read(root / "layout.json")
    for i in range(5):
        fields = edited["Pr"][0][i].split("|")
        fields[7] = str(float(fields[7]) - 0.2)
        edited["Pr"][0][i] = "|".join(fields)
    write(root / "edited.json", edited)
    write(
        root / "trial.json",
        dict(target="a1", start=[2.45, -0.7, 90], waypoints=[[2.45, 1.6, 90], [1.9, 2.5, 180]]),
    )
    write(root / "fixture.json", dict(synthetic=True, seed=seed))


def placement(rows, root, config, out, smoke, live):
    grouped = defaultdict(list)
    keys = set()
    for r in rows:
        grouped[r["group"]].append(r)
        keys.update([r["support"], r["item"]])
    if smoke:
        keys = {"desk", "book", "box"}
        grouped = {
            "1": [
                dict(rows[i], support="desk", item=item, u=u, v=0.5)
                for i, (item, u) in enumerate([("book", 0.25), ("box", 0.75)])
            ]
        }
        make_fixture(root, 1)
    else:
        if (
            len(rows) != config["placements"]
            or len({r["support"] for r in rows}) != config["supports"]
            or len({r["item"] for r in rows}) != config["items"]
        ):
            raise ValueError("Unexpected placement manifest size")
    cached = read(root / "predictions.json") if not (live or smoke) else {}
    logs = {s: {} for s in config["strategies"]}
    with tempfile.TemporaryDirectory() as tmp:
        assets = load_assets(root / "assets", keys, Path(tmp))
        for group, batch in grouped.items():
            if not (2 <= len(batch) <= 10 and len({(r["support"], r["seed"]) for r in batch}) == 1):
                raise ValueError(group)
            host = assets[batch[0]["support"]]
            side = float(max(4, max(host.size[:2]) + 2))
            size = [side, side, float(max(3, host.size[2] + 2))]
            primary = SimpleNamespace(
                asset=host, key="a0", xy=np.array([side / 2] * 2), angle=0, light=None
            )
            small = {}
            relations = []
            predictions = {}
            for i, r in enumerate(batch):
                k = f"b{i}"
                u, v = float(r["u"]), float(r["v"])
                small[k] = (assets[r["item"]], ("Fixed", "R", u, v), None)
                relations.append(("a0", "S", k, "front"))
                if smoke:
                    x, y = primary.xy + (np.array([u, v]) - 0.5) * host.size[:2]
                    z = host.size[2]
                    predictions[k] = [
                        dict(xyz=[x, y, z + gap], yaw_deg=0) for gap in [0.04, 0.01, 0]
                    ]
                elif not live:
                    predictions[k] = cached[r["id"]]
            for strategy in config["strategies"]:
                poses = predictions if strategy.startswith("llm") and predictions else None
                records, attempts = physics.assemble(
                    [primary],
                    small,
                    relations,
                    assets,
                    size,
                    int(batch[0]["seed"]),
                    strategy=strategy,
                    poses=poses,
                )
                for i, r in enumerate(batch):
                    k = f"b{i}"
                    info = attempts[k]
                    if live and not smoke and strategy == "llm":
                        predictions[k] = dict(initial=info["predictions"][0])
                    logs[strategy][r["id"]] = dict(
                        **info, pose=records.get(k, {}).get("transform"), group=group
                    )
            write(
                out / f"group_{group}.json",
                {s: {r["id"]: v[r["id"]] for r in batch} for s, v in logs.items()},
            )
    write(out / "predictions.json", {k: v["predictions"] for k, v in logs["llm-star"].items()})
    result = {}
    for name, attempts in logs.items():
        complete = [a for a in attempts.values() if "max_cm" in a]
        result[name] = dict(
            attempts=len(attempts),
            stable_pct=rate(sum(v["stable"] for v in attempts.values()), len(attempts)),
            trajectories=len(complete),
            drift_cm=mean([a["max_cm"] for a in complete]),
            drift_deg=mean([a["max_deg"] for a in complete]),
        )
    return result
