"""Small deterministic KMeans, so the worker needs no scikit-learn."""

import logging

import numpy as np

log = logging.getLogger(__name__)


def _sq_distance(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    # Expanded form keeps memory at (samples x clusters), not (samples x clusters x dims).
    return np.maximum(
        np.square(x).sum(axis=1)[:, None]
        + np.square(centers).sum(axis=1)[None, :]
        - 2.0 * x @ centers.T,
        0.0,
    )


def _plus_plus(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    centers = [x[int(rng.integers(len(x)))]]
    for _ in range(1, k):
        dist = _sq_distance(x, np.asarray(centers)).min(axis=1)
        total = dist.sum()
        if total <= 0:
            centers.append(x[int(rng.integers(len(x)))])
            continue
        centers.append(x[int(rng.choice(len(x), p=dist / total))])
    return np.asarray(centers, dtype=np.float64)


def _lloyd(x: np.ndarray, centers: np.ndarray, max_iter: int, tol: float):
    labels = np.zeros(len(x), dtype=np.int32)
    for iteration in range(max_iter):
        dist = _sq_distance(x, centers)
        new_labels = dist.argmin(axis=1)
        moved = not np.array_equal(new_labels, labels)
        labels = new_labels
        previous = centers.copy()
        for index in range(len(centers)):
            members = x[labels == index]
            if len(members):
                centers[index] = members.mean(axis=0)
            else:  # Re-seed an empty cluster at the worst-fit point.
                centers[index] = x[int(dist.min(axis=1).argmax())]
        delta = float(np.square(centers - previous).sum())
        log.debug("KMeans iteration %d: moved=%s delta=%.6g", iteration + 1, moved, delta)
        if not moved or delta <= tol:
            break
    dist = _sq_distance(x, centers)
    labels = dist.argmin(axis=1).astype(np.int32)
    inertia = float(dist[np.arange(len(x)), labels].sum())
    return labels, centers, inertia


def fit(
    features: np.ndarray,
    k: int,
    seed: int = 42,
    n_init: int = 10,
    max_iter: int = 300,
    tol: float = 1e-4,
    normalize: bool = True,
):
    """Return (labels, centers, inertia). Rows are samples, columns features."""
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or len(x) == 0:
        raise ValueError("KMeans needs a non-empty 2-D feature matrix")
    k = max(1, min(int(k), len(x)))
    log.debug("KMeans input: samples=%s dims=%s k=%s seed=%s n_init=%s",
              len(x), x.shape[1], k, seed, n_init)
    if normalize:
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        x = x / np.clip(norms, 1e-12, None)

    rng = np.random.default_rng(seed)
    best = None
    try:
        for attempt in range(max(1, n_init)):
            centers = _plus_plus(x, k, rng)
            labels, centers, inertia = _lloyd(x, centers, max_iter, tol)
            log.debug("KMeans init %d/%d inertia=%.6g", attempt + 1, n_init, inertia)
            if best is None or inertia < best[2]:
                best = (labels, centers, inertia)
    except Exception:
        log.exception("KMeans fitting failed")
        raise
    log.debug("KMeans best inertia=%.6g", best[2])
    return best
