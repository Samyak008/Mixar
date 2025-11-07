import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import trimesh


def load_mesh(path: str) -> Tuple[trimesh.Trimesh, np.ndarray]:
    mesh = trimesh.load(path, process=False)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    return mesh, verts


def vertex_stats(vertices: np.ndarray) -> Dict[str, Any]:
    return {
        "n_vertices": int(vertices.shape[0]),
        "min": vertices.min(axis=0).tolist(),
        "max": vertices.max(axis=0).tolist(),
        "mean": vertices.mean(axis=0).tolist(),
        "std": vertices.std(axis=0).tolist(),
    }


def save_json(obj: Dict, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf8") as f:
        json.dump(obj, f, indent=2)


def save_vertices_csv(vertices: np.ndarray, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, vertices, delimiter=",", header="x,y,z", comments="")


def normalize_minmax(v: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Min-Max normalize to [0, 1] range."""
    v_min = v.min(axis=0)
    v_max = v.max(axis=0)
    span = np.where(v_max - v_min == 0, 1.0, v_max - v_min)
    norm = (v - v_min) / span
    return norm, (v_min, v_max)


def denormalize_minmax(norm_v: np.ndarray, meta: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Reverse min-max normalization."""
    v_min, v_max = meta
    return norm_v * (v_max - v_min) + v_min


def normalize_unit_sphere(v: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, float]]:
    """Normalize to fit within unit sphere."""
    centroid = v.mean(axis=0)
    centered = v - centroid
    max_dist = np.linalg.norm(centered, axis=1).max()
    max_dist = float(max_dist) if max_dist != 0 else 1.0
    norm = centered / max_dist
    return norm, (centroid, max_dist)


def denormalize_unit_sphere(norm_v: np.ndarray, meta: tuple[np.ndarray, float]) -> np.ndarray:
    """Reverse unit sphere normalization."""
    centroid, max_dist = meta
    return norm_v * max_dist + centroid


def quantize(norm_v: np.ndarray, bins: int = 1024) -> np.ndarray:
    """Quantize normalized [0,1] coordinates to integer bins."""
    clipped = np.clip(norm_v, 0.0, 1.0)
    return np.floor(clipped * (bins - 1)).astype(np.int64)


def dequantize(q: np.ndarray, bins: int = 1024) -> np.ndarray:
    """Dequantize integer bins back to [0,1] range."""
    return q.astype(np.float64) / (bins - 1)


def mse(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    """Calculate Mean Squared Error per-axis and total."""
    per_axis = np.mean((a - b) ** 2, axis=0)
    total = float(np.mean((a - b) ** 2))
    return per_axis, total


def mae(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    """Calculate Mean Absolute Error per-axis and total."""
    per_axis = np.mean(np.abs(a - b), axis=0)
    total = float(np.mean(np.abs(a - b)))
    return per_axis, total


def save_mesh(vertices: np.ndarray, faces: np.ndarray, outpath: str) -> None:
    """Save mesh to file."""
    import trimesh

    m = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    m.export(outpath)