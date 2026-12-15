import tempfile, unittest, time
from pathlib import Path
from unittest.mock import patch
import pybullet as p
import numpy as np
import trimesh
import main
from ipscene import physics, planning
from evaluation import metrics, experiments as exp, baselines
from ipscene.assets import load_assets
from ipscene.geometry import transform
from ipscene.export import export
from ipscene.idlo import walls


class Protocol(unittest.TestCase):
    def test_manifests(self):
        tables = exp.TABLES
        self.assertEqual(len(tables), 9)
        for name, count in dict(
            radius=80,
            comparison=260,
            physcene=60,
            ablation=80,
            paths=80,
            placement=1000,
            editing=40,
            navigation=40,
        ).items():
            self.assertEqual(len(exp.manifest(tables[name])), count)
        rows = exp.manifest(tables["placement"])
        self.assertEqual(len(set(r["support"] for r in rows)), 20)
        self.assertEqual(len(set(r["item"] for r in rows)), 25)
        self.assertTrue(
            all(2 <= sum(r["group"] == g for r in rows) <= 10 for g in {v["group"] for v in rows})
        )

    def test_single_timer(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            exp.make_fixture(path, 1)
            meta = planning.read(path / "meta.json")
            layout = planning.read(path / "layout.json")
            planning.write(path / "catalog.json", meta["primary"] + meta["secondary"])

            def slow(func):
                def wrapper(*args, **kwargs):
                    deadline = time.perf_counter() + 0.02
                    while time.perf_counter() < deadline:
                        time.sleep(0.002)
                    return func(*args, **kwargs)

                return wrapper

            with patch.object(
                planning,
                "chat",
                side_effect=slow(
                    lambda *a, **k: meta
                    if len(a) == 3 and "professional interior designer" in a[0]
                    else layout
                ),
            ), patch.object(main, "load_assets", side_effect=slow(load_assets)), patch.object(
                main, "export", side_effect=slow(export)
            ):
                report = main.main(
                    [
                        "--prompt",
                        "Study",
                        "--count",
                        "1",
                        "--assets",
                        str(path / "assets"),
                        "--catalog",
                        str(path / "catalog.json"),
                        "--out",
                        str(path / "run"),
                        "--iterations",
                        "2",
                    ]
                )
            t = report["candidates"][0]
            for key in ("t1_seconds", "t2_seconds", "retrieval_load_seconds", "export_seconds"):
                self.assertGreaterEqual(t[key], 0.019)
            self.assertGreaterEqual(
                t["single_seconds"], t["shared_seconds"] + t["worker_seconds"] - 1.0e-6
            )
            self.assertLessEqual(t["seconds"], report["batch_seconds"])


class Physics(unittest.TestCase):
    def setUp(self):
        p.connect(p.DIRECT)
        self.size = [4.0, 4.0, 2.8]
        self.room = dict(
            door=dict(wall="wall1", position=0.5, width=1, height=2.05),
            windows=[dict(wall="wall2", position=0.5, width=1.2, sill=0.8, height=1.0)],
        )

    def tearDown(self):
        p.disconnect()

    def test_openings(self):
        surfaces = physics.start(self.size, self.room)
        for x, h, expected in [(2, 1, -1), (1, 1, surfaces["wall1"]), (2, 2.2, surfaces["wall1"])]:
            self.assertEqual(p.rayTest([x, -0.5, h], [x, 0.5, h])[0][0], expected)
        for h, hit in [(0.6, True), (1, False), (2, True)]:
            self.assertEqual(p.rayTest([3.5, 2, h], [4.5, 2, h])[0][0] == surfaces["wall2"], hit)
        for proxy in metrics.PROXIES:
            final = metrics.follow(
                dict(pose=[2, -0.7, 90], proxy=proxy), [[2, 0.7, 90]], surfaces.values()
            )
            self.assertAlmostEqual(final[1], 0.7)
            blocked = metrics.follow(
                dict(pose=[1, -0.7, 90], proxy=proxy), [[1, 0.7, 90]], surfaces.values()
            )
            self.assertLess(blocked[1], 0.0)

    def test_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            export(dict(room=self.room, size=self.size, objects={}), {}, Path(tmp))
            graph = trimesh.load_scene(Path(tmp) / "scene.glb")
            glb = []
            for name in graph.graph.nodes_geometry:
                if name.startswith("room_4"):
                    continue
                T, key = graph.graph[name]
                v = graph.geometry[key].copy().apply_transform(T).vertices[:, [0, 2, 1]] * [
                    1,
                    -1,
                    1,
                ]
                glb.append(np.array([v.min(0), v.max(0)]))
            reference = walls(self.size, self.room)
            self.assertEqual(len(glb), len(reference))
            for box in reference:
                self.assertTrue(any(np.allclose(b, box, atol=1.0e-6) for b in glb))
            for v in [[2, -0.05, 1], [4.05, 2, 1]]:
                self.assertFalse(any(((b[0] < v) & (b[1] > v)).all() for b in glb))

    def test_field_of_view(self):
        target = physics.solid(np.array([[2.45, -0.65, 0], [2.55, 2.65, 1.4]]))
        wall = physics.solid(np.array([[1.47, -1, 0], [1.5, 1.65, 2]]))
        start = [0.5, 1, 0.7]
        points = np.array([[2.45, 1, 0.7], [2.45, 2.5, 0.7]])
        tri = np.repeat(points[:, None, :], 3, axis=1)
        self.assertEqual(p.rayTest(start, points[0])[0][0], wall)
        self.assertEqual(p.rayTest(start, [2.5, 2.54, 0.7])[0][0], target)
        trial = dict(target="a", pose=[0.5, 1, 0], eye=0.7)
        result = metrics.navigation(trial, dict(a=target), dict(a=tri))
        self.assertAlmostEqual(result["angle_deg"], 0)
        self.assertTrue(result["in_range"])
        self.assertFalse(result["success"])
        trial["pose"][2] = 15
        self.assertTrue(metrics.navigation(trial, dict(a=target), dict(a=tri))["success"])

    def test_placement_pairing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exp.make_fixture(root, 1)
            config = dict(exp.TABLES["placement"], placements=2, supports=1, items=2)
            rows = [
                dict(id=str(i), group="1", item=item, support="desk", u=0.5, v=v, seed=2026)
                for i, (v, item) in enumerate([(0.25, "book"), (0.75, "box")])
            ]

            def reply(system, data, *image):
                if image:
                    return dict(accept=True)
                spec = planning.json.loads(data)["placement"]
                return dict(xyz=[2, 2 + (spec[3] - 0.5) * 1.55, 0.78], yaw_deg=0)

            with patch.object(planning, "chat", side_effect=reply) as chat:
                result = exp.placement(rows, root, config, root, False, True)
                self.assertEqual(chat.call_count, 4)
            self.assertTrue(all(v["attempts"] == 2 for v in result.values()))
            self.assertEqual(result, exp.placement(rows, root, config, root, False, False))

    def test_llm_revision_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            exp.make_fixture(folder, 1)
            assets = load_assets(folder / "assets", ["desk", "book"], folder / "cache")
            bodies = physics.start(self.size)
            T = transform([1.5, 1.5, 0])
            bodies["a"] = physics.load(assets["desk"], T)
            frames = dict(a=(T, assets["desk"].size))
            pictures = []

            def reply(*args):
                if len(args) > 2:
                    pictures.append(args[2].read_bytes())
                return dict(xyz=[1.5, 1.5, 0.8], yaw_deg=0, accept=False)

            with patch.object(planning, "chat", side_effect=reply) as chat:
                _, info = baselines.direct(
                    "llm-star",
                    assets["book"],
                    ("Fixed", "R", 0.5, 0.5),
                    "a",
                    "S",
                    "front",
                    frames,
                    bodies,
                    self.size,
                    np.random.default_rng(0),
                )
                self.assertEqual(chat.call_count, 3)
                self.assertEqual(len(info["predictions"]), 3)
                self.assertTrue(all(f.startswith(b"\x89PNG") for f in pictures))
                self.assertEqual(len(pictures), 2)
