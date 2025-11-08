"""Test normalization invariance under transformations."""
import numpy as np
from pathlib import Path
from transformations import generate_transformed_versions
from utils import normalize_minmax, normalize_unit_sphere, quantize, dequantize
from utils import denormalize_minmax, denormalize_unit_sphere, mse, save_json

def test_normalization_invariance(mesh_path: str, outdir: str, n_versions: int = 5):
    """Test if normalization produces consistent results across transformations."""
    versions, faces, verts_orig = generate_transformed_versions(mesh_path, n_versions)
    
    results = {
        'minmax': {'errors': [], 'normalized_stats': []},
        'unitsphere': {'errors': [], 'normalized_stats': []}
    }
    
    for i, version in enumerate(versions):
        verts_trans = version['vertices']
        
        # Test MinMax
        norm_mm, meta_mm = normalize_minmax(verts_trans)
        results['minmax']['normalized_stats'].append({
            'min': norm_mm.min(axis=0).tolist(),
            'max': norm_mm.max(axis=0).tolist(),
            'std': norm_mm.std(axis=0).tolist()
        })
        
        # Quantize -> Dequantize -> Denormalize
        q_mm = quantize(norm_mm, bins=1024)
        deq_mm = dequantize(q_mm, bins=1024)
        recon_mm = denormalize_minmax(deq_mm, meta_mm)
        
        # Error vs transformed original (not original-original)
        _, error = mse(verts_trans, recon_mm)
        results['minmax']['errors'].append(float(error))
        
        # Test UnitSphere
        norm_us, meta_us = normalize_unit_sphere(verts_trans)
        results['unitsphere']['normalized_stats'].append({
            'min': norm_us.min(axis=0).tolist(),
            'max': norm_us.max(axis=0).tolist(),
            'std': norm_us.std(axis=0).tolist()
        })
        
        norm_us_01 = (norm_us + 1.0) / 2.0
        q_us = quantize(norm_us_01, bins=1024)
        deq_us_01 = dequantize(q_us, bins=1024)
        deq_us = deq_us_01 * 2.0 - 1.0
        recon_us = denormalize_unit_sphere(deq_us, meta_us)
        
        _, error = mse(verts_trans, recon_us)
        results['unitsphere']['errors'].append(float(error))
    
    # Check consistency (errors should be similar across versions)
    results['minmax']['mean_error'] = float(np.mean(results['minmax']['errors']))
    results['minmax']['std_error'] = float(np.std(results['minmax']['errors']))
    results['unitsphere']['mean_error'] = float(np.mean(results['unitsphere']['errors']))
    results['unitsphere']['std_error'] = float(np.std(results['unitsphere']['errors']))
    
    Path(outdir).mkdir(parents=True, exist_ok=True)
    save_json(results, str(Path(outdir) / 'invariance_test.json'))
    
    print(f"\n=== Invariance Test Results ===")
    print(f"MinMax - Mean Error: {results['minmax']['mean_error']:.6e}, Std: {results['minmax']['std_error']:.6e}")
    print(f"UnitSphere - Mean Error: {results['unitsphere']['mean_error']:.6e}, Std: {results['unitsphere']['std_error']:.6e}")
    
    return results