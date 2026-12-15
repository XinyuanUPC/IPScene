import tempfile, unittest
import base64, json, os
from unittest.mock import patch
from io import BytesIO
from PIL import Image
import trimesh
from pathlib import Path
import numpy as np
import pybullet as p
import main
from evaluation import evaluate
from ipscene import demo, planning, physics, idlo
from ipscene.geometry import transform, corners
from ipscene.assets import load_assets
from evaluation.metrics import measure, follow
from evaluation.aggregation import pool, human, preliminary


def row(key, xyz, primary=True):
    return dict(asset=key, primary=primary, transform=transform(xyz).tolist())


class Pipeline(unittest.TestCase):
    def test_prompt_to_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = demo.make(root)
            assets = load_assets(
                root / "assets", [p.name for p in (root / "assets").iterdir()], root / "cache"
            )
            layout = demo.layout(assets, meta)
            dest = root / "out"
            args = [
                "main.py",
                "--prompt",
                "A compact study lounge",
                "--assets",
                str(root / "assets"),
                "--out",
                str(dest),
                "--candidate",
                "0",
            ]
            with patch.object(planning, "chat", side_effect=[meta, layout]) as chat, patch(
                "sys.argv", args
            ), patch("builtins.print"):
                main.main()
                self.assertEqual(chat.call_count, 2)
                self.assertIn("a0|desk|desk|", chat.call_args.args[1])
            with patch("sys.argv", ["evaluation/evaluate.py", str(dest)]), patch("builtins.print"):
                evaluate.main()
            report = planning.read(dest / "metrics.json")["summary"]
            self.assertEqual(report["counts"]["objects"], 12)
            self.assertEqual(report["counts"]["joints"], 2)
            self.assertIsNone(report["HR"])
            self.assertTrue(trimesh.load_scene(dest / "layout_0" / "scene.glb").geometry)


class Cases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        path = Path(cls.tmp.name)
        cls.meta = demo.make(path)
        demo.write_asset(path / "assets", "barrier", [((0, 0, 0), (0.2, 3, 1.6), "eeeeee")])
        cls.assets = load_assets(
            path / "assets", [v.name for v in (path / "assets").iterdir()], path / "cache"
        )
        cls.layout = demo.layout(cls.assets, cls.meta)
        p.connect(p.DIRECT)

    @classmethod
    def tearDownClass(cls):
        p.disconnect()
        cls.tmp.cleanup()

    def scene(self, objects, **kw):
        return dict(size=[4, 3, 2.8], objects=objects, door=dict(wall="wall4", position=0.5), **kw)

    def test_force(self):
        owners = np.array([0, 1])
        for width in [0.2, 0.95]:
            b = np.array(
                [[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], [[0.22, 0.3, 0.1], [0.22 + width, 0.61, 0.75]]]
            )
            e, f = idlo.space(b, owners, 2)
            for k in (0, 1):
                delta = np.zeros_like(b)
                delta[1, :, k] = 1e-6
                self.assertAlmostEqual(
                    (idlo.space(b - delta, owners, 2)[0] - idlo.space(b + delta, owners, 2)[0])
                    / 2e-6,
                    f[1, k],
                )
            np.testing.assert_allclose(f[0], -f[1])

    def test_sweep(self):
        for key in ["cabinet", "drawer", "desk"]:
            a = self.assets[key]
            geo, boxes, anchors, motion = a.occupancy(0)
            self.assertLessEqual(len(boxes), 10)
            points = np.vstack(
                [v for _, v, _ in a.parts()] + [corners(b) for m in motion.values() for b in m]
            )
            inside = (
                (points[:, None] >= boxes[:, 0] - 1e-8) & (points[:, None] <= boxes[:, 1] + 1e-8)
            ).all(2)
            self.assertTrue(inside.any(1).all())
            self.assertEqual(len(anchors), 4 if key == "desk" else 1)

    def test_propagation(self):
        boxes = [np.array([[[0, 0, 0], [1, 1, 1]]]) + [i * 1.01, 0, 0] for i in range(4)]
        f = idlo.propagate(
            np.array([[1.0, 0], [0, 0], [0, 0], [0, 0]]), boxes, [False] * 3 + [True]
        )
        np.testing.assert_allclose(f[:, 0], [1, 0.5, 0.25, 0])

    def test_contact_and_penetration(self):
        objects = dict(
            a=row("box", [1, 1, 0]), b=row("box", [1.2, 1, 0]), c=row("box", [0.05, 1, 0], False)
        )
        r = measure(self.scene(objects), self.assets)
        self.assertEqual(r["outside"], ["c"])
        self.assertEqual(r["colliding"], [])
        objects.update(d=row("box", [1.1, 1, 0], False), e=row("box", [1.1, 1, 0.02], False))
        rr = measure(self.scene(objects), self.assets)
        self.assertEqual(len(rr["colliding"]), 4)
        self.assertEqual(pool([r, rr])["OCR_pct"], 50.0)

    def test_access(self):
        objects = dict(a=row("barrier", [2, 1.5, 0]), b=row("box", [3.5, 1.5, 0]))
        s = self.scene(objects)
        self.assertEqual(measure(s, self.assets)["unreachable"], ["b"])
        self.assertEqual(measure(s, self.assets, corners=True)["unreachable"], [])
        del objects["a"]
        self.assertEqual(measure(s, self.assets)["unreachable"], [])

    def test_corridor_repair(self):
        proposal = dict(
            Pr=[
                [
                    "a0|coffee|table|.55|1.1|.46|2|.72|0|0|0|0|0",
                    "a1|coffee|table|.55|1.1|.46|2|2.28|0|0|0|0|0",
                    "a2|box|box|.2|.22|.19|3.55|1.5|0|0|0|0|0",
                ]
            ],
            Se=[],
            Re=[""],
        )
        for path in ["astar", "line", "off"]:
            items, _, _ = planning.parse(proposal, 0, self.assets, 1)
            s = self.scene({})
            layout = idlo.Layout(items, s["size"], s["door"], path)
            self.assertIn(2, layout.passage(layout.boxes())[1])
            result = layout.run(10)
            self.assertEqual(result["unreachable"], ["a2"] if path == "off" else [])

    def test_waypoints(self):
        bodies = physics.start([4, 3, 2.8])
        bodies["barrier"] = physics.load(self.assets["barrier"], transform([2, 1.5, 0]))
        pos = follow(dict(pose=[1, 1, 0]), [[3, 1, 0]], bodies.values())
        self.assertAlmostEqual(pos[0], 1.6, delta=0.021)

    def test_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = BytesIO()
            Image.new("RGB", (90, 90)).save(image, format="PNG")
            reference = root / "ref.png"
            reference.write_bytes(image.getvalue())
            payload = dict(data=[dict(b64_json=base64.b64encode(image.getvalue()).decode())])

            def reply(data):
                return BytesIO(json.dumps(data).encode())

            def chat(data):
                return reply(dict(choices=[dict(message=dict(content=json.dumps(data)))]))

            responses = [
                chat(self.meta),
                reply(payload),
                reply(payload),
                chat(self.layout),
                chat(self.layout),
                chat(dict(size_m=[0.4, 0.6, 0.2], mass=3.0, description="test")),
            ]
            with patch.dict(
                os.environ,
                IPSCENE_API_BASE="https://example.invalid/v1",
                IPSCENE_MODEL="mock",
                IPSCENE_IMAGE_MODEL="mock",
            ), patch.object(planning, "urlopen", side_effect=responses) as request:
                meta = planning.chat(planning.prompt("meta"), "study", reference)
                planning.images(meta, root)
                self.assertEqual(len(list(root.glob("*.png"))), 12)
                layout = planning.reason(meta, self.assets)
                self.assertEqual(
                    planning.reason(meta, self.assets, edit="keep", layout=layout), self.layout
                )
                (root / "box").mkdir()
                trimesh.creation.box([0.4, 0.2, 0.6]).export(root / "box" / "sample.glb")
                planning.infer_rigid(dict(primary=[dict(key="box")], secondary=[]), root, root)
                asset = load_assets(root, ["box"], root / "cache")["box"]
                np.testing.assert_allclose(asset.size, [0.4, 0.6, 0.2])
                self.assertEqual(request.call_count, 6)

    def test_joints(self):
        s = self.scene(dict(a=row("drawer", [1, 1, 0]), b=row("box", [1.46, 1, 0.30], False)))
        r = measure(s, self.assets)
        self.assertEqual(r["counts"]["blocked"], 1)
        self.assertFalse(r["pairs"])
        self.assertEqual(pool([r])["JMCR_pct"], 100)

    def test_navigation(self):
        s = self.scene(dict(a=row("box", [2, 1, 0.6])))
        n = dict(navigation=[dict(target="a", pose=[1, 1, yaw], eye=0.7) for yaw in (0, 45)])
        r = pool([measure(s, self.assets, annotations=n)])
        self.assertAlmostEqual(r["NE_m"], 0.9)
        self.assertEqual(r["SR_pct"], 50)
        s["objects"]["c"] = row("barrier", [1.5, 1.5, 0])
        self.assertFalse(measure(s, self.assets, annotations=n)["navigation"][0]["visible"])

    def test_skip(self):
        size = [4, 3, 2.8]
        bodies = physics.start(size)
        bodies["a"] = physics.load(self.assets["box"], transform([1, 1, 0]))
        frames = {"a": (transform([1, 1, 0]), self.assets["box"].size)}
        T, info = physics.place(
            self.assets["cabinet"],
            ["Fixed", "N", 0, 0],
            "a",
            "C",
            "front",
            frames,
            bodies,
            size,
            np.random.default_rng(0),
        )
        self.assertIsNone(T)
        r = pool(
            [measure(self.scene({"a": row("box", [1, 1, 0])}, attempts={"b": info}), self.assets)]
        )
        self.assertEqual(r["stable_pct"], 0)
        self.assertIsNone(r["drift_cm"])

    def test_assembly(self):
        size = planning.size(self.meta, self.layout)
        items, se, rel = planning.parse(self.layout, 0, self.assets, 42)
        solver = idlo.Layout(items, size, self.meta["door"])
        stats = solver.run(30)
        self.assertLess(stats["space"], stats["initial"][0])
        objects, log = physics.assemble(items, se, rel, self.assets, size, 42)
        self.assertEqual(len(objects), 12)
        self.assertTrue(all(a["stable"] for a in log.values()))
        self.assertEqual(objects["b1"]["parent"], "b0")
        self.assertAlmostEqual(log["b3"]["gravity"][1], 1.0)

    def test_ratings(self):
        r = human(
            [
                dict(ratings=[[10, 8, 6, True], [7, 7, 7, True]], edits=[True] * 5),
                dict(ratings=[[4, 4, 4, True], [3, 3, 3, False]], edits=[True] * 4 + [False]),
            ]
        )
        self.assertEqual(r["HR"], 5.5)
        self.assertEqual(r["UR_pct"], 50)
        self.assertEqual(r["ESR_pct"], 50)
        self.assertGreater(r["alpha_HR"], 0.8)
        p = preliminary(
            [
                dict(model="m", input="a", variant="full", scores=[[5] * 6, [4] * 6]),
                dict(model="m", input="a", variant="suite", scores=[[3], [2]]),
            ]
        )
        self.assertEqual(p["mean_drop"]["m"]["suite"], 2)


if __name__ == "__main__":
    unittest.main()
