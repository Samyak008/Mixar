"""Generate rotated and translated versions of meshes."""
import numpy as np
from scipy.spatial.transform import Rotation
from utils import load_mesh, save_mesh

def apply_random_rotation(vertices: np.ndarray, seed: int = None) -> tuple[np.ndarray, np.ndarray]:
    """Apply random 3D rotation."""
    if seed:
        np.random.seed(seed)
    
    # Random rotation matrix
    rotation = Rotation.random()
    rot_matrix = rotation.as_matrix()
    
    rotated = vertices @ rot_matrix.T
    return rotated, rot_matrix

def apply_random_translation(vertices: np.ndarray, scale: float = 5.0, seed: int = None) -> tuple[np.ndarray, np.ndarray]:
    """Apply random translation."""
    if seed:
        np.random.seed(seed)
    
    translation = np.random.uniform(-scale, scale, size=3)
    translated = vertices + translation
    return translated, translation

def generate_transformed_versions(mesh_path: str, n_versions: int = 5) -> list:
    """Generate multiple randomly transformed versions."""
    mesh, verts_orig = load_mesh(mesh_path)
    faces = np.array(mesh.faces) if hasattr(mesh, 'faces') else None
    
    versions = []
    
    for i in range(n_versions):
        # Apply random rotation + translation
        verts_rot, rot_mat = apply_random_rotation(verts_orig, seed=i*10)
        verts_trans, trans_vec = apply_random_translation(verts_rot, seed=i*10+1)
        
        versions.append({
            'vertices': verts_trans,
            'rotation': rot_mat,
            'translation': trans_vec,
            'seed': i
        })
    
    return versions, faces, verts_orig