"""Pure binary-mask geometry: skeleton length, geodesic centreline, width and curl."""
from __future__ import annotations

from collections import deque
import math

import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.measure import euler_number
from skimage.morphology import skeletonize

_SQRT2 = math.sqrt(2.0)
_FORWARD_STEPS = ((0, 1), (1, -1), (1, 0), (1, 1))


def _skeleton_total_length(sk: np.ndarray) -> float:
    """Total edge length of a 1-pixel skeleton, counting diagonal steps as sqrt(2)."""
    if sk.sum() < 2:
        return float(sk.sum())
    ys, xs = np.nonzero(sk)
    pts = set(zip(ys.tolist(), xs.tolist()))
    orth = 0
    diag = 0
    for y, x in pts:
        for dy, dx in _FORWARD_STEPS:
            if (y + dy, x + dx) in pts:
                if dy == 0 or dx == 0:
                    orth += 1
                else:
                    diag += 1
    return float(orth + diag * np.sqrt(2.0))


def _longest_geodesic_path(sk: np.ndarray) -> tuple[float, list[tuple[int, int]]]:
    """Longest geodesic path along an 8-connected skeleton via double BFS."""
    ys, xs = np.nonzero(sk)
    n_pts = len(ys)
    if n_pts == 0:
        return 0.0, []
    if n_pts == 1:
        return 1.0, [(int(ys[0]), int(xs[0]))]

    pts = list(zip(ys.tolist(), xs.tolist()))
    pt_set = set(pts)
    adj: dict[tuple[int, int], list[tuple[tuple[int, int], float]]] = {p: [] for p in pts}
    for y, x in pts:
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                q = (y + dy, x + dx)
                if q in pt_set:
                    adj[(y, x)].append((q, _SQRT2 if (dy and dx) else 1.0))

    def farthest(
        start: tuple[int, int],
    ) -> tuple[tuple[int, int], float, dict[tuple[int, int], tuple[int, int] | None]]:
        dist: dict[tuple[int, int], float] = {start: 0.0}
        prev: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
        queue: deque[tuple[int, int]] = deque([start])
        while queue:
            u = queue.popleft()
            du = dist[u]
            for v, w in adj[u]:
                nd = du + w
                if v not in dist or nd < dist[v]:
                    dist[v] = nd
                    prev[v] = u
                    queue.append(v)
        far = max(dist, key=dist.__getitem__)
        return far, dist[far], prev

    best_len = 0.0
    best_path: list[tuple[int, int]] = []
    visited: set[tuple[int, int]] = set()
    for p in pts:
        if p in visited:
            continue
        u, _, prev_u = farthest(p)
        visited.update(prev_u.keys())
        v, length, prev_v = farthest(u)
        if length > best_len or not best_path:
            path: list[tuple[int, int]] = []
            cur: tuple[int, int] | None = v
            while cur is not None:
                path.append(cur)
                cur = prev_v[cur]
            best_len = length
            best_path = path
    return best_len, best_path


def _width_profile_from_skeleton(mask_bool: np.ndarray, sk: np.ndarray) -> np.ndarray:
    """Diameter (2 * EDT radius) at every pixel along the ordered centreline."""
    _, path = _longest_geodesic_path(sk)
    if not path:
        return np.empty(0, dtype=np.float64)
    dt = distance_transform_edt(mask_bool)
    coords = np.asarray(path, dtype=int)
    return 2.0 * dt[coords[:, 0], coords[:, 1]].astype(np.float64)


def _midbody_width_from_profile(profile: np.ndarray) -> float:
    """Median diameter across the central 40% (0.30-0.70) of a width profile."""
    n = len(profile)
    if n == 0:
        return float("nan")
    i0 = int(0.30 * n)
    i1 = max(i0 + 1, int(0.70 * n))
    return float(np.median(profile[i0:i1]))


def skeleton_diagnostics(mask: np.ndarray) -> dict[str, float | int | bool]:
    """Geodesic length, total skeleton length, endpoint count and cycle flag.

    ``extra_branch_px`` (total minus geodesic) is the skeleton length NOT on the
    longest path: the branched-clump signal the QC filters use. It is ~0 for a
    clean single worm and large for two touching animals.
    """
    sk = skeletonize(np.asarray(mask, dtype=bool))
    geo_len, _ = _longest_geodesic_path(sk)
    total_len = _skeleton_total_length(sk)
    ys, xs = np.nonzero(sk)
    pts = set(zip(ys.tolist(), xs.tolist()))
    n_endpoints = 0
    for y, x in pts:
        n = sum(
            1
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
            if (dy or dx) and (y + dy, x + dx) in pts
        )
        if n == 1:
            n_endpoints += 1
    has_cycle = bool(n_endpoints == 0 or euler_number(sk, connectivity=2) < 1)
    return {
        "geo_len_px": float(geo_len),
        "total_len_px": total_len,
        "extra_branch_px": float(total_len - geo_len),
        "n_endpoints": int(n_endpoints),
        "has_cycle": has_cycle,
    }


def skeleton_length(mask: np.ndarray) -> float:
    """Total length of a binary mask's skeleton, counting diagonal steps as sqrt(2)."""
    sk = skeletonize(np.asarray(mask, dtype=bool))
    return _skeleton_total_length(sk)


def geodesic_path(skeleton: np.ndarray) -> list[tuple[int, int]]:
    """Ordered longest geodesic path through an 8-connected 1-pixel skeleton.

    The skeleton is taken as given, so a caller that already has one (the review UI
    does, because it also draws the skeleton) is not made to recompute it.
    """
    _, path = _longest_geodesic_path(np.asarray(skeleton, dtype=bool))
    return path


def ordered_centreline(mask: np.ndarray) -> np.ndarray:
    """Return an (N, 2) array of (row, col) pixels along the longest geodesic path."""
    sk = skeletonize(np.asarray(mask, dtype=bool))
    _, path = _longest_geodesic_path(sk)
    if not path:
        return np.empty((0, 2), dtype=int)
    return np.asarray(path, dtype=int)


def width_profile(mask: np.ndarray) -> np.ndarray:
    """Return the local body diameter (2 * distance to background) along the centreline."""
    mask_bool = np.asarray(mask, dtype=bool)
    sk = skeletonize(mask_bool)
    return _width_profile_from_skeleton(mask_bool, sk)


def midbody_width(mask: np.ndarray) -> float:
    """Return median body diameter over the central 40% (0.30-0.70) of the centreline."""
    return _midbody_width_from_profile(width_profile(mask))


def midbody_marker(mask: np.ndarray) -> tuple[int, int, float]:
    """``(row, col, radius)`` at the centreline midpoint.

    ``radius`` is the central-40% median used by :func:`midbody_width`, so the marker
    drawn on a review crop is exactly the measurement the table records.
    """
    mask_bool = np.asarray(mask, dtype=bool)
    sk = skeletonize(mask_bool)
    _, path = _longest_geodesic_path(sk)
    if not path:
        return -1, -1, float("nan")
    y, x = path[len(path) // 2]
    profile = _width_profile_from_skeleton(mask_bool, sk)
    return int(y), int(x), _midbody_width_from_profile(profile) / 2.0


def curl(mask: np.ndarray) -> float:
    """Return geodesic centreline length divided by straight-line endpoint distance."""
    sk = skeletonize(np.asarray(mask, dtype=bool))
    geo_len, path = _longest_geodesic_path(sk)
    if len(path) < 2:
        return float("nan")
    (y0, x0), (y1, x1) = path[0], path[-1]
    ep_dist = math.hypot(y1 - y0, x1 - x0)
    if ep_dist == 0.0:
        return float("inf") if geo_len > 0.0 else float("nan")
    return float(geo_len / ep_dist)
