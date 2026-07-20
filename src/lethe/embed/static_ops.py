"""Static embedding operations: pure functions over embeddings.

Pure functions that depend only on the current graph state, not history.
Cosine similarity, batch cosine, unit_vector, and normalization.
"""

from __future__ import annotations

import logging

import numpy as np

from lethe.embed.smooth import zeros_f32

log = logging.getLogger(__name__)


def unit_vector(v: np.ndarray, *, eps: float = 1e-8) -> np.ndarray:
    """L2-normalize to S^(D-1).  Returns zero vector if norm < eps."""
    norm = float(np.linalg.norm(v))
    if norm > eps:
        return (v / norm).astype(np.float32)
    return np.zeros_like(v, dtype=np.float32)


def weighted_centroid(embs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Strength-weighted centroid, L2-normalized to S^(D-1).

    Negative weights are clamped to zero (defensive — callers pass GA-derived
    strengths which are non-negative by construction, but upstream bugs
    should not flip the centroid). Empty input returns a zero vector.
    """
    if embs.shape[0] == 0:
        dim = embs.shape[1] if embs.ndim == 2 else 0
        return np.zeros(dim, dtype=np.float32)
    w = np.maximum(weights.astype(np.float64), 0.0) + 1e-8
    raw = (w @ embs / w.sum()).astype(np.float32)
    return unit_vector(raw)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity in [-1, 1]. Returns 0 for zero/NaN/mismatched vectors."""
    if a.shape != b.shape or a.shape[0] == 0:
        if a.shape != b.shape and a.shape[0] > 0 and b.shape[0] > 0:
            log.warning(
                "EMBED_DIM_MISMATCH: scalar cosine got shapes %s vs %s — "
                "returning 0.0 (goal_alignment maps to neutral 0.5)",
                a.shape,
                b.shape,
            )
        return 0.0
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def batch_cosine_similarity(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Cosine similarity between each row of matrix and a single vector.

    Returns 1-D array of similarities in [-1, 1]. Rows with near-zero
    norm get 0.0. If vector norm is near-zero, returns all zeros.
    Non-finite rows (NaN/Inf) are zeroed with a warning.
    """
    if matrix.ndim != 2 or vector.ndim != 1:
        return np.zeros(matrix.shape[0] if matrix.ndim == 2 else 0, dtype=np.float32)
    if matrix.shape[0] > 0 and matrix.shape[1] != vector.shape[0]:
        n_mismatch: int = matrix.shape[0]
        log.warning(
            "EMBED_DIM_MISMATCH: matrix has %d cols but vector has %d dims — "
            "returning zeros for %d rows",
            matrix.shape[1],
            vector.shape[0],
            n_mismatch,
        )
        return np.zeros(n_mismatch, dtype=np.float32)
    if not bool(np.all(np.isfinite(vector))):
        log.warning("EMBED_NON_FINITE: vector contains NaN/Inf — returning zeros")
        return zeros_f32(matrix.shape[0])
    v_norm = float(np.linalg.norm(vector))
    if v_norm < 1e-8:
        n_rows: int = matrix.shape[0]
        return np.zeros(n_rows, dtype=np.float32)
    row_finite = np.all(np.isfinite(matrix), axis=1)
    n_bad = int((~row_finite).sum())
    if n_bad > 0:
        clean = matrix.copy()
        clean[~row_finite] = 0.0
        log.warning(
            "EMBED_NON_FINITE: %d/%d matrix rows contain NaN/Inf — zeroed",
            n_bad,
            matrix.shape[0],
        )
    else:
        clean = matrix
    row_norms = np.linalg.norm(clean, axis=1)
    dots: np.ndarray = clean @ vector
    safe_norms = np.maximum(row_norms * v_norm, 1e-8)
    return np.clip(dots / safe_norms, -1.0, 1.0).astype(np.float32)


def normalize_cosine(raw: float) -> float:
    """Map raw cosine [-1, 1] → score [0, 1] via affine transform + clip."""
    return max(0.0, min(1.0, 0.5 * (1.0 + raw)))


def goal_alignment(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity mapped to [0, 1]. Canonical GA scoring function.

    Returns 0.0 (not 0.5) for degenerate inputs — shape mismatch, NaN,
    or zero-norm vectors should not produce neutral confidence.
    """
    if a.shape != b.shape or a.shape[0] == 0:
        return 0.0
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return normalize_cosine(cosine_similarity(a, b))


def normalize_cosine_batch(raw: np.ndarray) -> np.ndarray:
    """Map raw cosine array [-1, 1] → scores [0, 1] via affine + hard clip."""
    return np.clip(0.5 * (1.0 + raw), 0.0, 1.0).astype(np.float32)
