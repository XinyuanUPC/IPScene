from collections import Counter, defaultdict
import numpy as np


def mean(values):
    return float(np.mean(values)) if len(values) else None


def rate(n, d):
    return 100 * n / d if d else None


def alpha(rows, kind):
    units = [np.array(row, float) for row in rows if len(row) >= 2]
    if not units:
        return None
    pooled = np.concatenate(units)
    if kind == "ordinal":
        values, counts = np.unique(pooled, return_counts=True)
        ranks = np.cumsum(counts) - counts / 2
        units = [ranks[np.searchsorted(values, u)] for u in units]
        pooled = np.concatenate(units)

    def disagreement(u):
        if kind == "nominal":
            freq = np.unique(u, return_counts=True)[1]
            return (len(u) ** 2 - freq @ freq) / (len(u) - 1)
        return 2 * len(u) * np.var(u, ddof=1)

    expected = disagreement(pooled)
    return float(1 - sum(map(disagreement, units)) / expected) if expected > 0 else None


def human(notes):
    scores = []
    votes = []
    edits = []
    for data in notes:
        if "ratings" in data:
            rows = data["ratings"]
            if len(rows) < 2:
                raise ValueError("At least two ratings per layout")
            vals = np.array([v[:3] for v in rows], float)
            if any(len(v) != 4 or type(v[3]) != bool for v in rows) or not np.all(
                (vals >= 0) & (vals <= 10)
            ):
                raise ValueError("Invalid rating")
            scores.append(vals)
            votes.append([v[3] for v in rows])
        if "edits" in data:
            v = data["edits"]
            if len(v) != 5 or any(type(x) != bool for x in v):
                raise ValueError("Expected five edit judgments")
            edits.append(all(v))
    hr = [v.mean(1) for v in scores]
    return dict(
        rated=len(scores),
        criteria=np.mean([v.mean(0) for v in scores], 0).tolist() if scores else None,
        HR=mean([s.mean() for s in hr]),
        UR_pct=rate(sum(map(all, votes)), len(votes)),
        alpha_HR=alpha(hr, "interval"),
        alpha_usability=alpha(votes, "nominal"),
        edited=len(edits),
        ESR_pct=rate(sum(edits), len(edits)),
    )


def preliminary(rows):
    values = {}
    scores = []
    criteria = defaultdict(list)
    drops = defaultdict(lambda: defaultdict(list))
    for row in rows:
        model, scene, component = row["model"], row["input"], row["variant"]
        ratings = np.asarray(row["scores"], float)
        if (
            ratings.ndim != 2
            or ratings.shape[1] != (6 if component == "full" else 1)
            or len(ratings) < 2
            or not np.isin(ratings, range(1, 6)).all()
        ):
            raise ValueError("Invalid preliminary ratings")
        if (model, scene, component) in values:
            raise ValueError("Duplicate preliminary layout")
        values[model, scene, component] = ratings[:, 0].mean()
        scores.append(ratings[:, 0])
        if component == "full":
            criteria[model].append(ratings[:, 1:].mean(0))
    for (model, scene, component), score in values.items():
        if component != "full":
            drops[model][component].append(values[model, scene, "full"] - score)
    return dict(
        alpha_overall=alpha(scores, "ordinal"),
        criteria={m: np.mean(v, 0).tolist() for m, v in criteria.items()},
        mean_drop={m: {k: mean(v) for k, v in groups.items()} for m, groups in drops.items()},
    )


def pool(results):
    counts = Counter()
    for row in results:
        counts.update(row["counts"])
    stats = {
        metric + "_pct": rate(counts[a], counts[b])
        for metric, a, b in [
            ("OOB", "outside", "objects"),
            ("OCR", "colliding", "objects"),
            ("ISR", "reachable", "primary"),
            ("JMCR", "blocked", "joints"),
            ("stable", "stable", "attempts"),
        ]
    }
    drift = [d for row in results for d in row["drift"]]
    nav = [t for row in results for t in row["navigation"]]
    times = [v["layout_seconds"] for v in results if v["layout_seconds"] is not None]
    single = [v["single_seconds"] for v in results if v.get("single_seconds") is not None]
    stats.update(
        single_trials=len(single),
        single_seconds=mean(single),
        single_seconds_std=float(np.std(single)) if single else None,
        inaccessible_pct=rate(counts["primary"] - counts["reachable"], counts["primary"]),
        trajectories=len(drift),
        drift_cm=mean([v[0] for v in drift]),
        drift_deg=mean([v[1] for v in drift]),
        layout_seconds=mean(times),
        layout_seconds_std=float(np.std(times)) if times else None,
        trials=len(nav),
        SR_pct=rate(sum(t["success"] for t in nav), len(nav)),
        NE_m=mean([t["NE_m"] for t in nav]),
    )
    return dict(scenes=len(results), counts=dict(counts), **stats)
