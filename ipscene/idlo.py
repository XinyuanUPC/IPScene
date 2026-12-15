from collections import deque
from heapq import heappop, heappush
import numpy as np
from scipy.ndimage import binary_propagation
from scipy.spatial import cKDTree
from .geometry import yaw

STEP = 0.05
GRID = 0.1
RADIUS = 0.35
REACH = 0.8
HEIGHT = 1.8


def walls(size):
    x, y, z = size
    return np.array(
        [
            [[0, -0.1, 0], [x, 0, z]],
            [[x, 0, 0], [x + 0.1, y, z]],
            [[0, y, 0], [x, y + 0.1, z]],
            [[-0.1, 0, 0], [0, y, z]],
        ]
    )


def entrance(size, door):
    x, y = size[:2]
    u = float(door["position"])
    if not 0 <= u <= 1:
        raise ValueError("Invalid door position")
    return np.array([[x * u, 0], [x, y * u], [x * u, y], [0, y * u]])[
        int(door["wall"].removeprefix("wall")) - 1
    ]


def grid(size):
    return np.stack(np.meshgrid(*[np.arange(0.05, l, GRID) for l in size[:2]], indexing="ij"), -1)


def bfs(points, free, start):
    mask = np.zeros_like(free)
    if free.any():
        d = np.sum((points - start) ** 2, axis=2)
        d[~free] = np.inf
        mask.flat[d.argmin()] = True
        return binary_propagation(mask, np.ones((3, 3)), mask=free)
    return mask


def space(boxes, owners, n):
    i, j = np.triu_indices(len(boxes), 1)
    ok = (owners[i] != owners[j]) & ((owners[i] < n) | (owners[j] < n))
    i, j = i[ok], j[ok]
    c = boxes.mean(1)
    w = boxes[:, 1] - boxes[:, 0]
    diff = c[i] - c[j]
    s = (w[i] + w[j]) / 2 - abs(diff)
    keep = (s > 1e-10).all(1)
    i, j, s, diff = i[keep], j[keep], s[keep], diff[keep]
    clip = np.minimum(w[i], w[j])
    d = np.minimum(s, clip)
    axis = s[:, :2].argmin(1)
    ids = np.arange(len(s))
    depth = s[ids, axis]
    energy = np.sum(d[:, 2] * (d[:, 0] * d[:, 1] + depth ** 2))
    g = d[:, 1::-1] * (s[:, :2] < clip[:, :2])
    g[ids, axis] += 2 * depth
    g *= d[:, 2, None] * np.where(diff[:, :2] >= 0, 1.0, -1.0)
    forces = np.zeros((n + 4, 2))
    np.add.at(forces, owners[i], g)
    np.add.at(forces, owners[j], -g)
    return energy, forces[:n]


def footprint(points, boxes, r):
    result = np.zeros(points.shape[:2], bool)
    for a, b in boxes:
        if a[2] >= HEIGHT or b[2] <= 0:
            continue
        delta = np.maximum(np.maximum(a[:2] - points, points - b[:2]), 0)
        result |= (delta ** 2).sum(2) < r * r
    return result


def route(start, end, cost):
    start, end = tuple(start), tuple(end)
    dist = {start: 0}
    prev = {}
    heap = [(0, 0, start)]
    while heap:
        _, value, node = heappop(heap)
        if node == end:
            path = [node]
            while node != start:
                node = prev[node]
                path.append(node)
            return path[::-1]
        if value > dist[node]:
            continue
        for a, b in np.ndindex(3, 3):
            x, y = node[0] + a - 1, node[1] + b - 1
            if not (0 <= x < cost.shape[0] and 0 <= y < cost.shape[1]):
                continue
            alt = value + np.hypot(a - 1, b - 1) * cost[x, y]
            if alt < dist.get((x, y), np.inf):
                dist[x, y] = alt
                prev[x, y] = node
                heappush(heap, (alt + np.hypot(x - end[0], y - end[1]), alt, (x, y)))
    return []


def closest(points, a, b):
    v = b - a
    return a + np.clip((points - a) @ v / max(v @ v, 1e-15), 0, 1)[..., None] * v


def corridor(a, b, boxes, r):
    lo, hi = boxes[:, 0, :2], boxes[:, 1, :2]
    v = b - a
    t = (boxes[:, :, :2] - a) / np.where(v == 0, 1, v)
    lower = np.where(v == 0, -np.inf, t.min(1))
    upper = np.where(v == 0, np.inf, t.max(1))
    cross = np.maximum(0, lower.max(1)) <= np.minimum(1, upper.min(1))
    cross &= np.all((v != 0) | ((a >= lo) & (a <= hi)), axis=1)
    corners = np.stack(
        [lo, hi, np.column_stack((lo[:, 0], hi[:, 1])), np.column_stack((hi[:, 0], lo[:, 1]))], 1
    )
    near = ((corners - closest(corners, a, b)) ** 2).sum(2).min(1) < r * r
    for p in (a, b):
        near |= ((np.clip(p, lo, hi) - p) ** 2).sum(1) < r * r
    return (near | cross) & (boxes[:, 0, 2] < HEIGHT) & (boxes[:, 1, 2] > 0)


def overlaps(a, b):
    return ((a[:, None, 1] > b[:, 0] + 1e-8) & (a[:, None, 0] < b[:, 1] - 1e-8)).all(2)


def propagate(force, boxes, fixed, step=STEP):
    queue = deque(np.flatnonzero(np.linalg.norm(force, axis=1) > 0))
    queued = set(queue)
    done = set()
    while queue:
        i = queue.popleft()
        done.add(i)
        moved = boxes[i] + np.r_[force[i] * step, 0.0]
        for j, other in enumerate(boxes):
            if fixed[j] or j in done:
                continue
            if (overlaps(moved, other) & ~overlaps(boxes[i], other)).any():
                force[j] += 0.5 * force[i]
                if j not in queued:
                    queue.append(j)
                    queued.add(j)
    return force


class Layout:
    def __init__(self, items, size, door, path="line", spread=True, radius=RADIUS):
        self.size = np.array(size, float)
        self.items = items
        self.path = path
        self.spread = spread
        self.r = radius
        self.xy = np.array([o.xy for o in items], float)
        self.fixed = np.array([o.asset.fixed for o in items], bool)
        self.fixed_walls = walls(size)
        self.points = grid(size)
        self.start = entrance(size, door) if door else np.zeros(2)
        self.n = len(items)
        self.groups = {}
        self.bounds = []
        self.normals = np.zeros_like(self.xy, bool)
        for i, o in enumerate(items):
            self.groups.setdefault(o.sid or -(i + 1), []).append(i)
            self.bounds.append([-o.geo[0, :2], self.size[:2] - o.geo[1, :2]])
        self.bounds = np.array(self.bounds)
        if (self.bounds[:, 0] > self.bounds[:, 1] + 1e-8).any():
            raise ValueError("Furniture exceeds room dimensions")

    def project(self):
        for i, o in enumerate(self.items):
            a, b = self.bounds[i]
            if self.fixed[i]:
                self.normals[i] = True
                continue
            self.xy[i] = np.clip(self.xy[i], a, b)
            if o.wall:
                front = yaw(o.angle)[:2, 0]
                k = abs(front).argmax()
                self.normals[i, k] = True
                self.xy[i, k] = a[k] if front[k] > 0 else b[k]

    def boxes(self):
        return [o.dual + np.r_[p, 0.0] for o, p in zip(self.items, self.xy)]

    def passage(self, boxes):
        p = self.points
        r = self.r
        permanent = ((p < r) | (p > self.size[:2] - r)).any(2)
        masks = []
        anchors = []
        for i, (o, pos) in enumerate(zip(self.items, self.xy)):
            b = o.geo + np.r_[pos, 0.0]
            masks.append(footprint(p, [b], r))
            if self.fixed[i]:
                permanent |= masks[-1]
            anchors.append(o.anchors + pos)
        count = np.sum(masks, axis=0)
        reachable = bfs(p, (count == 0) & ~permanent, self.start)
        source = np.argwhere(reachable)
        force = np.zeros_like(self.xy)
        missing = []
        tree = None
        if self.path == "astar":
            costs = np.ones_like(count, float)
            for j, mask in enumerate(masks):
                low, high = self.bounds[j]
                slack = np.minimum(self.xy[j] - low, high - self.xy[j]).min()
                costs[mask] += 8 + min(80.0, 0.3 / max(0.002, slack))
            costs[permanent] = np.inf
        for i, targets in enumerate(anchors):
            goal = (cKDTree(targets).query(p)[0] <= REACH) & ~masks[i] & ~permanent
            if (goal & reachable).any():
                continue
            missing.append(i)
            if not goal.any() or not len(source):
                continue
            if tree is None:
                tree = cKDTree(source)
            dest = np.argwhere(goal)
            distances, idx = tree.query(dest)
            u = distances.argmin()
            first, last = source[idx[u]], dest[u]
            cells = route(first, last, costs) if self.path == "astar" else [first, last]
            line = [p[tuple(x)] for x in cells]
            for j, ob in enumerate(boxes):
                if j == i or self.fixed[j]:
                    continue
                candidates = []
                for a, b in zip(line, line[1:]):
                    if corridor(a, b, ob, r).any():
                        d = self.xy[j] - closest(self.xy[j], a, b)
                        candidates.append((np.linalg.norm(d), d, b - a))
                if not candidates:
                    continue
                length, d, tangent = min(candidates, key=lambda x: x[0])
                if length < 1e-8:
                    side = np.array([-tangent[1], tangent[0]])
                    side /= max(np.linalg.norm(side), 1e-9)

                    def clearance(v):
                        for t in np.arange(0.05, max(self.size[:2]) * 2, 0.05):
                            pos = self.xy[j] + t * v
                            if (pos < self.bounds[j, 0]).any() or (pos > self.bounds[j, 1]).any():
                                return t
                            if any(
                                overlaps(ob + np.r_[t * v, 0], boxes[k]).any()
                                for k in np.flatnonzero(self.fixed)
                            ):
                                return t
                        return np.inf

                    d = max([side, -side], key=clearance)
                force[j] += d / (np.linalg.norm(d) + 1e-6)
        if self.spread:
            propagate(force, boxes, self.fixed)
        return force, missing

    def run(self, iterations=None, use_space=True):
        self.project()
        groups = [np.array(v) for v in self.groups.values()]
        for ids in groups:
            if len(ids) < 2:
                continue
            who = np.concatenate([np.full(len(self.items[j].dual), j) for j in ids])
            for _ in range(100):
                b = np.vstack([self.items[j].dual + np.r_[self.xy[j], 0] for j in ids])
                _, f = space(b, who, self.n)
                f[self.normals] = 0.0
                self.xy[~self.fixed] += STEP * f[~self.fixed]
                self.project()
        self.project()
        budget = iterations if iterations is not None else (1000 if self.n > 10 else 500)
        if budget < 1:
            raise ValueError("iterations must be positive")
        who = np.concatenate(
            [np.full(len(o.dual), i) for i, o in enumerate(self.items)]
            + [np.arange(self.n, self.n + 4)]
        )
        history = []
        for _ in range(budget):
            boxes = self.boxes()
            energy, g = space(np.vstack([*boxes, self.fixed_walls]), who, self.n)
            if not use_space:
                g.fill(0.0)
            f, missing = self.passage(boxes) if self.path != "off" else (np.zeros_like(g), [])
            history.append([energy, float(-np.sum(f * self.xy)), len(missing)])
            update = STEP * (g + f)
            for ids in groups:
                delta = update[ids].mean(0)
                delta[self.normals[ids].any(0)] = 0.0
                low = (self.bounds[ids, 0] - self.xy[ids]).max(0)
                high = (self.bounds[ids, 1] - self.xy[ids]).min(0)
                self.xy[ids] += np.clip(delta, low, high)
        for o, pos in zip(self.items, self.xy):
            o.xy = pos.copy()
        final = self.boxes()
        residual = space(np.vstack([*final, self.fixed_walls]), who, self.n)[0]
        return dict(
            steps=len(history),
            initial=history[0],
            last=history[-1],
            space=float(residual),
            unreachable=[self.items[i].key for i in self.passage(final)[1]],
        )
