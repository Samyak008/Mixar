"""Adaptive quantization based on local vertex density - FIXED VERSION."""
import numpy as np
from scipy.spatial import cKDTree
from utils import normalize_minmax, denormalize_minmax, mse, mae

def compute_local_density(vertices: np.ndarray, k: int = 10) -> np.ndarray:
    """Compute local density using k-nearest neighbors."""
    tree = cKDTree(vertices)
    distances, _ = tree.query(vertices, k=k+1)  # +1 because point itself is included
    
    # Use mean distance to k neighbors as density measure
    # Smaller distance = higher density -> need MORE bins
    avg_distances = distances[:, 1:].mean(axis=1)
    
    # Invert: high density (small distance) -> high value
    # Add small epsilon to avoid division by zero
    density = 1.0 / (avg_distances + 1e-8)
    
    # Normalize density to [0, 1]
    density_norm = (density - density.min()) / (density.max() - density.min() + 1e-8)
    
    return density_norm


def adaptive_quantize_spatial(norm_v: np.ndarray, density: np.ndarray, 
                               bins_min: int = 512, bins_max: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """
    Adaptive quantization using spatial regions instead of per-vertex.
    Divides space into voxels and applies uniform bins within each voxel.
    """
    # Divide normalized space [0,1]³ into a grid
    grid_size = 8  # 8×8×8 voxel grid
    voxel_bins = np.zeros((grid_size, grid_size, grid_size), dtype=int)
    
    # Compute density per voxel
    voxel_density = np.zeros((grid_size, grid_size, grid_size))
    voxel_counts = np.zeros((grid_size, grid_size, grid_size))
    
    # Clamp vertices to [0, 1]
    norm_v_clamped = np.clip(norm_v, 0.0, 0.999999)
    
    # Assign vertices to voxels
    voxel_indices = (norm_v_clamped * grid_size).astype(int)
    
    for i in range(norm_v.shape[0]):
        vx, vy, vz = voxel_indices[i]
        voxel_density[vx, vy, vz] += density[i]
        voxel_counts[vx, vy, vz] += 1
    
    # Average density per voxel
    mask = voxel_counts > 0
    voxel_density[mask] /= voxel_counts[mask]
    
    # Normalize voxel density
    if voxel_density.max() > 0:
        voxel_density_norm = voxel_density / voxel_density.max()
    else:
        voxel_density_norm = voxel_density
    
    # Assign bins to voxels: high density -> more bins
    voxel_bins = (bins_min + (bins_max - bins_min) * voxel_density_norm).astype(int)
    voxel_bins = np.maximum(voxel_bins, bins_min)  # Ensure minimum
    
    # Quantize vertices based on their voxel's bin count
    quantized = np.zeros_like(norm_v, dtype=np.int64)
    bins_used = np.zeros(norm_v.shape[0], dtype=int)
    
    for i in range(norm_v.shape[0]):
        vx, vy, vz = voxel_indices[i]
        bins = voxel_bins[vx, vy, vz]
        bins_used[i] = bins
        quantized[i] = np.floor(np.clip(norm_v[i], 0.0, 1.0) * (bins - 1)).astype(np.int64)
    
    return quantized, bins_used


def adaptive_dequantize(q: np.ndarray, bins_per_vertex: np.ndarray) -> np.ndarray:
    """Dequantize with variable bin sizes."""
    dequantized = np.zeros_like(q, dtype=np.float64)
    
    for i in range(q.shape[0]):
        bins = bins_per_vertex[i]
        dequantized[i] = q[i].astype(np.float64) / (bins - 1)
    
    return dequantized