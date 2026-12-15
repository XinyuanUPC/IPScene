import base64, json, mimetypes, os, re
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from urllib.request import Request, urlopen
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, data):
    Path(path).write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8"
    )


def prompt(name):
    path = ROOT / "prompts"
    text = (path / f"{name}.txt").read_text(encoding="utf8")
    if name == "meta":
        for file in ("Cand_pri_list.json", "Cand_sec_list.json"):
            text += "\n" + file + " = " + json.dumps(read(path / file))
    return text


def request(endpoint, body):
    base = os.environ["IPSCENE_API_BASE"].rstrip("/")
    headers = {"Content-Type": "application/json"}
    if os.getenv("IPSCENE_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["IPSCENE_API_KEY"]
    with urlopen(
        Request(base + endpoint, json.dumps(body).encode(), headers), timeout=600
    ) as response:
        return json.load(response)


def chat(system, text, image=None, model=None):
    content = text
    if image:
        mime = mimetypes.guess_type(str(image))[0]
        uri = "data:" + mime + ";base64," + base64.b64encode(image.read_bytes()).decode()
        content = [dict(type="text", text=text), dict(type="image_url", image_url=dict(url=uri))]
    result = request(
        "/chat/completions",
        dict(
            model=model or os.environ["IPSCENE_MODEL"],
            response_format=dict(type="json_object"),
            messages=[dict(role="system", content=system), dict(role="user", content=content)],
        ),
    )
    return json.loads(result["choices"][0]["message"]["content"])


def images(meta, out):
    out.mkdir(exist_ok=True, parents=True)
    entries = {}
    for obj in meta["primary"] + meta["secondary"]:
        key = obj["key"]
        if not re.fullmatch("[a-zA-Z0-9_-]+", key):
            raise ValueError(key)
        entries[key] = obj
    for i in range(0, len(entries), 9):
        batch = list(entries.values())[i : i + 9]
        text = (
            prompt("images")
            .replace("[Furniture List]", json.dumps(batch))
            .replace("[Additional Constraints]", json.dumps(meta["constraints"]))
        )
        response = request(
            "/images/generations",
            dict(model=os.environ["IPSCENE_IMAGE_MODEL"], prompt=text, size="1024x1024"),
        )
        im = Image.open(BytesIO(base64.b64decode(response["data"][0]["b64_json"])))
        for n, e in enumerate(batch):
            y, x = divmod(n, 3)
            im.crop(
                (
                    x * im.width // 3,
                    y * im.height // 3,
                    (x + 1) * im.width // 3,
                    (y + 1) * im.height // 3,
                )
            ).save(out / (e["key"] + ".png"))


def size(meta, layout=None):
    w = meta["walls"]
    if len(w) != 4 or any(abs(w[i]["length"] - w[i + 2]["length"]) > 1e-6 for i in (0, 1)):
        raise ValueError("Expected four rectangular walls")
    xy = [w[0]["length"], w[1]["length"]]
    if layout and layout["Size"] not in (None, "None"):
        xy = layout["Size"]
    dims = np.array([*xy, w[0]["height"]], float)
    if dims.shape != (3,) or not np.all(np.isfinite(dims) & (dims > 0)):
        raise ValueError("Room size")
    return dims


def infer_rigid(meta, root, images):
    for obj in meta["primary"] + meta["secondary"]:
        key = obj["key"]
        if not re.fullmatch("[a-zA-Z0-9_-]+", key):
            raise ValueError(key)
        folder = root / key
        if any(
            (folder / name).exists() for name in ("asset.json", "basic.urdf", "basic_info.json")
        ):
            continue
        if not any((folder / name).is_file() for name in ("model.obj", "sample.glb", key + ".glb")):
            raise FileNotFoundError(folder)
        result = chat(
            "Estimate realistic dimensions and mass of this rigid object. Return JSON with size_m [depth,width,height] in meters, mass in kg and description. Use its image, category and context.",
            json.dumps(obj),
            images / (key + ".png"),
        )
        dims = np.array(result["size_m"], float)
        if dims.shape != (3,) or not (dims > 0).all() or not float(result["mass"]) > 0:
            raise ValueError(key)
        write(folder / "asset.json", {k: result[k] for k in ("size_m", "mass", "description")})


def retrieve(meta, catalog):
    rows = read(catalog)
    for obj in meta["primary"] + meta["secondary"]:
        category = obj["category"].strip().casefold()
        matches = [r for r in rows if r["category"].strip().casefold() == category]
        if not matches:
            raise ValueError(f"Missing catalog category: {category}")
        words = lambda text: set(re.findall(r"\w+", text.casefold()))
        wanted = words(obj["description"])

        def rank(row):
            found = words(row.get("description", ""))
            return (row["key"] == obj["key"], len(wanted & found) / max(1, len(wanted | found)))

        obj["key"] = max(matches, key=rank)["key"]
    return meta


def reason(meta, assets, image=None, edit=None, layout=None, count=None):
    physical = []
    for kind, prefix in [("primary", "a"), ("secondary", "b")]:
        for i, item in enumerate(meta[kind]):
            k = item["key"]
            a = assets[k]
            physical.append(
                "|".join(
                    [
                        prefix + str(i),
                        k,
                        item["category"],
                        a.meta.get("description", item["description"]),
                        *[f"{v:.6f}" for v in a.size],
                    ]
                )
            )
    context = dict(scene=meta, room=size(meta).tolist(), objects=physical)
    system = prompt("structured") + "\n" + prompt("design")
    if count:
        system += f"\nOverride the default proposal count. Return exactly {count} candidates in Pr and Re."
    if edit:
        context.update(original=layout, edits=edit)
        system += "\nRevise the given T2. Preserve unaffected objects, room boundaries and the number of proposals. Use supplied assets only. Apply every requested change consistently to Pr, Se and Re."
    return chat(system, json.dumps(context), image)


def parse(layout, index, assets, seed):
    rng = np.random.default_rng(seed)
    if len(layout["Pr"]) != len(layout["Re"]):
        raise ValueError("Pr/Re mismatch")
    items = []
    secondary = {}
    known = set()
    for primary, rows in [(True, layout["Pr"][index]), (False, layout["Se"])]:
        for row in rows:
            idx, key, cate, l, w, h, *tail = row.split("|")
            if idx in known or not re.fullmatch(("a" if primary else "b") + r"\d+", idx):
                raise ValueError(idx)
            known.add(idx)
            asset = assets[key]
            if not np.allclose(asset.size, np.array([l, w, h], float), atol=0.0051):
                raise ValueError("Asset dimensions changed: " + key)
            if primary:
                x, y, ori, sid, wall, li, lc = tail
                angle = float(ori) if ori.lower() != "random" else rng.uniform(0, 360)
                geo, dual, anchors, motion = asset.occupancy(angle)
                light = [float(v) for v in lc.strip("[]{}()").split(",")] if int(li) else None
                if light and (len(light) != 3 or not all(0 <= v <= 1 for v in light)):
                    raise ValueError(lc)
                items.append(
                    SimpleNamespace(
                        key=idx,
                        asset=asset,
                        xy=np.array([x, y], float),
                        angle=angle,
                        sid=int(sid),
                        wall=bool(int(wall)),
                        geo=geo,
                        dual=dual,
                        anchors=anchors,
                        light=light,
                    )
                )
            else:
                mode, coord, u, v, li = tail
                if mode not in ("Fixed", "FixedW", "Random") or coord not in ("A", "N", "R"):
                    raise ValueError(row)
                secondary[idx] = (
                    asset,
                    (mode, coord, float(u), float(v)),
                    [0.5, 0.5, 1] if int(li) else None,
                )
    if not items:
        raise ValueError("No primary objects")
    sources = {o.key for o in items} | {"wall1", "wall2", "wall3", "wall4", "ceiling", "floor"}
    relations = []
    for rule in layout["Re"][index].split("$"):
        if not rule:
            continue
        parent, rel, *children = rule.split("|")
        if parent not in sources or rel not in ("A", "S", "C"):
            raise ValueError(rule)
        for token in children:
            idx, sep, side = token.partition("#")
            if idx in sources or idx not in secondary:
                raise ValueError(token)
            if sep and (
                secondary[idx][1][0] == "Random" or side not in ["front", "back", "left", "right"]
            ):
                raise ValueError(token)
            if secondary[idx][1][0] == "FixedW" and not (parent.startswith("wall") and rel == "A"):
                raise ValueError(token)
            relations.append((parent, rel, idx, side or "front"))
            sources.add(idx)
    if set(secondary) - sources:
        raise ValueError("Missing secondary relations")
    return items, secondary, relations
