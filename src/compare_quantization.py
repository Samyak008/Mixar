"""Compare uniform vs adaptive quantization - FIXED VERSION."""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from utils import load_mesh, normalize_minmax, denormalize_minmax, quantize, dequantize, mse, mae, save_json
from adaptive_quantization import compute_local_density, adaptive_quantize_spatial, adaptive_dequantize

def compare_quantization_methods(mesh_path: str, outdir: str):
    """Compare uniform and adaptive quantization."""
    mesh, verts_orig = load_mesh(mesh_path)
    
    # Normalize
    norm_v, meta = normalize_minmax(verts_orig)
    
    # Compute local density (in original space for better measure)
    density = compute_local_density(verts_orig, k=15)
    
    # === Uniform Quantization ===
    q_uniform = quantize(norm_v, bins=1024)
    deq_uniform = dequantize(q_uniform, bins=1024)
    recon_uniform = denormalize_minmax(deq_uniform, meta)
    
    mse_uniform_per_axis, mse_uniform = mse(verts_orig, recon_uniform)
    mae_uniform_per_axis, mae_uniform = mae(verts_orig, recon_uniform)
    
    # === Adaptive Quantization (Spatial) ===
    q_adaptive, bins_per_vertex = adaptive_quantize_spatial(norm_v, density, bins_min=512, bins_max=2048)
    deq_adaptive = adaptive_dequantize(q_adaptive, bins_per_vertex)
    recon_adaptive = denormalize_minmax(deq_adaptive, meta)
    
    mse_adaptive_per_axis, mse_adaptive = mse(verts_orig, recon_adaptive)
    mae_adaptive_per_axis, mae_adaptive = mae(verts_orig, recon_adaptive)
    
    # Calculate improvement (positive = adaptive is better)
    improvement_mse = (mse_uniform - mse_adaptive) / mse_uniform * 100
    improvement_mae = (mae_uniform - mae_adaptive) / mae_uniform * 100
    
    # Save results
    results = {
        'uniform': {
            'mse_per_axis': mse_uniform_per_axis.tolist(),
            'mse_total': float(mse_uniform),
            'mae_total': float(mae_uniform),
            'bins': 1024,
            'total_bits': int(norm_v.shape[0] * 3 * 10)  # 10 bits per coordinate
        },
        'adaptive': {
            'mse_per_axis': mse_adaptive_per_axis.tolist(),
            'mse_total': float(mse_adaptive),
            'mae_total': float(mae_adaptive),
            'bins_stats': {
                'min': int(bins_per_vertex.min()),
                'max': int(bins_per_vertex.max()),
                'mean': float(bins_per_vertex.mean()),
                'median': float(np.median(bins_per_vertex))
            },
            'avg_bits_per_coord': float(np.log2(bins_per_vertex).mean())
        },
        'improvement': {
            'mse_reduction_percent': float(improvement_mse),
            'mae_reduction_percent': float(improvement_mae),
            'better_method': 'Adaptive' if improvement_mse > 0 else 'Uniform'
        }
    }
    
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    save_json(results, str(outdir / 'adaptive_comparison.json'))
    
    # Plot comparison
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Density distribution
    axes[0, 0].hist(density, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
    axes[0, 0].set_xlabel('Normalized Density')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Vertex Density Distribution')
    axes[0, 0].grid(alpha=0.3)
    
    # 2. Bins distribution (adaptive)
    axes[0, 1].hist(bins_per_vertex, bins=30, alpha=0.7, color='orange', edgecolor='black')
    axes[0, 1].set_xlabel('Bins Allocated')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title(f'Adaptive Bin Distribution\n(Mean: {bins_per_vertex.mean():.0f})')
    axes[0, 1].axvline(1024, color='red', linestyle='--', label='Uniform (1024)', linewidth=2)
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)
    
    # 3. MSE per axis comparison
    x = ['X', 'Y', 'Z']
    x_pos = np.arange(len(x))
    width = 0.35
    bars1 = axes[1, 0].bar(x_pos - width/2, mse_uniform_per_axis, width, 
                           label='Uniform', alpha=0.8, color='#1f77b4')
    bars2 = axes[1, 0].bar(x_pos + width/2, mse_adaptive_per_axis, width, 
                           label='Adaptive', alpha=0.8, color='#ff7f0e')
    axes[1, 0].set_xticks(x_pos)
    axes[1, 0].set_xticklabels(x)
    axes[1, 0].set_ylabel('MSE')
    axes[1, 0].set_title('MSE per Axis Comparison')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3, axis='y')
    
    # 4. Total error comparison
    methods = ['Uniform\n(1024 bins)', 'Adaptive\n(512-2048 bins)']
    mse_vals = [mse_uniform, mse_adaptive]
    mae_vals = [mae_uniform, mae_adaptive]
    
    x_pos = np.arange(len(methods))
    width = 0.35
    bars1 = axes[1, 1].bar(x_pos - width/2, mse_vals, width, label='MSE', alpha=0.8)
    bars2 = axes[1, 1].bar(x_pos + width/2, mae_vals, width, label='MAE', alpha=0.8)
    axes[1, 1].set_ylabel('Error')
    axes[1, 1].set_title('Total Error Comparison')
    axes[1, 1].set_xticks(x_pos)
    axes[1, 1].set_xticklabels(methods)
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3, axis='y')
    axes[1, 1].set_yscale('log')
    
    # Add improvement annotation
    if improvement_mse > 0:
        color = 'green'
        sign = '↓'
    else:
        color = 'red'
        sign = '↑'
    
    axes[1, 1].text(0.5, 0.95, f'MSE: {sign}{abs(improvement_mse):.1f}%',
                    transform=axes[1, 1].transAxes,
                    ha='center', va='top', fontsize=10, 
                    fontweight='bold', color=color,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(str(outdir / 'adaptive_comparison.png'), dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"\n=== Adaptive Quantization Results ===")
    print(f"Uniform MSE: {mse_uniform:.6e}")
    print(f"Adaptive MSE: {mse_adaptive:.6e}")
    print(f"Improvement: {improvement_mse:+.2f}% ({'Better' if improvement_mse > 0 else 'Worse'})")
    print(f"Avg bins used: {bins_per_vertex.mean():.1f} (range: {bins_per_vertex.min()}-{bins_per_vertex.max()})")
    
    return results