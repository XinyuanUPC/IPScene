import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation


def transform(x=(0, 0, 0), q=(0, 0, 0, 1)):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat(q).as_matrix()
    t[:3, 3] = x
    return t


def yaw(deg):
    return Rotation.from_euler("z", deg, degrees=True).as_matrix()


def apply(points, t):
    return points @ t[:3, :3].T + t[:3, 3]


def bounds(v):
    return np.array([v.min(0), v.max(0)])


def corners(box):
    return np.array(np.meshgrid(*box.T)).reshape(3, -1).T


def box_rotate(boxes, R):
    c = boxes.mean(1) @ R.T
    h = (boxes[:, 1] - boxes[:, 0]) @ abs(R.T) * 0.5
    return np.stack([c - h, c + h], 1)


def largest_empty(mask):
    heights = np.zeros(mask.shape[1], int)
    best = 0
    result = None
    for x, row in enumerate(mask):
        heights = np.where(row, 0, heights + 1)
        stack = []
        for y, h in enumerate([*heights, 0]):
            first = y
            while stack and stack[-1][1] > h:
                first, v = stack.pop()
                area = v * (y - first)
                if area > best:
                    best = area
                    result = (x + 1 - v, x + 1, first, y)
            if h and (not stack or stack[-1][1] < h):
                stack.append((first, h))
    return best, result


def raster(v, f, n):
    occ = np.zeros((n, n, n), bool)
    tri = v[f]
    while len(tri):
        lengths = np.sum((tri - np.roll(tri, 1, axis=1)) ** 2, axis=2)
        large = lengths.max(1) > 2.25
        small = tri[~large]
        if len(small):
            a = np.clip(small.min(1).astype(int), 0, n - 1)
            b = np.clip(small.max(1).astype(int), 0, n - 1)
            for delta in np.ndindex(3, 3, 3):
                occ[tuple(np.minimum(a + delta, b).T)] = True
        tri = tri[large]
        row = np.arange(len(tri))
        col = np.argmax(lengths[large], axis=1)
        mid = (tri[row, col] + tri[row, col - 1]) * 0.5
        other = tri.copy()
        tri[row, col] = mid
        other[row, col - 1] = mid
        tri = np.concatenate([tri, other])
    return ndimage.binary_fill_holes(occ)


def decompose(meshes, sweeps, n=40, budget=10):
    lo, hi = bounds(np.vstack([v for v, _ in meshes] + [b for b in sweeps]))
    step = np.maximum(hi - lo, 1e-7) / n
    occ = np.zeros((n, n, n), bool)
    for v, f in meshes:
        occ |= raster((v - lo) / step, f, n)
    for box in sweeps:
        a, b = np.clip(((box - lo) / step).astype(int), 0, n - 1)
        occ[tuple(slice(i, j + 1) for i, j in zip(a, b))] = True
    change = np.abs(np.diff(occ.mean((0, 1))))
    cuts = sorted(
        (
            np.argsort(-change)[: budget - 1][change[np.argsort(-change)[: budget - 1]] > 0.2] + 1
        ).tolist()
    )
    spans = [0, *cuts, n]
    rects = []
    for z, Z in zip(spans, spans[1:]):
        mask = occ[:, :, z:Z].any(2)
        if mask.any():
            rects.append((np.argwhere(mask), z, Z))
    i = 0
    while i < len(rects):
        pts, z, Z = rects[i]
        mask = np.zeros((n, n), bool)
        mask[tuple(pts.T)] = True
        labels, k = ndimage.label(mask)
        parts = []
        if 1 < k <= budget - len(rects) + 1:
            parts = [np.argwhere(labels == j) for j in range(1, k + 1)]
        else:
            (x, y), (X, Y) = bounds(pts)
            block = mask[x : X + 1, y : Y + 1]
            area, rect = largest_empty(block)
            if area > 0.3 * block.size:
                a, b, c, d = rect
                u, v = (pts - [x, y]).T
                inside = (u >= a) & (u < b)
                parts = [
                    pts[t] for t in (u < a, u >= b, inside & (v < c), inside & (v >= d)) if t.any()
                ]
        if 1 < len(parts) <= budget - len(rects) + 1:
            rects[i : i + 1] = [(part, z, Z) for part in parts]
        else:
            i += 1
    out = []
    for pts, z, Z in rects:
        (x, y), (X, Y) = bounds(pts)
        a, b = [x, y, z], [X + 1, Y + 1, Z]
        for start, end in out:
            if start[:2] == a[:2] and end[:2] == b[:2] and end[2] == z:
                end[2] = Z
                break
        else:
            out.append((a, b))
    return lo + np.array(out) * step
