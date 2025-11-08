import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from utils import (
    load_mesh, vertex_stats, save_json, save_vertices_csv,
    normalize_minmax, normalize_unit_sphere,
    denormalize_minmax, denormalize_unit_sphere,
    quantize, dequantize, mse, mae, save_mesh,
    render_mesh_to_file  # Add this
)


def inspect_mesh(input_path: str, outdir: str):
    mesh, verts = load_mesh(input_path)
    stats = vertex_stats(verts)
    print("Mesh:", input_path)
    print("  vertices:", stats["n_vertices"])
    print("  min (x,y,z):", stats["min"])
    print("  max (x,y,z):", stats["max"])
    print("  mean (x,y,z):", stats["mean"])
    print("  std  (x,y,z):", stats["std"])

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    
    # Save stats and original vertices
    save_json({"path": str(input_path), "stats": stats}, str(outdir / "stats.json"))
    save_vertices_csv(verts, str(outdir / "vertices_original.csv"))

    # Save mesh if faces available
    try:
        mesh.export(str(outdir / "original_mesh.ply"))
    except Exception:
        pass
    
    # NEW: Render and save visualization
    faces = np.array(mesh.faces) if hasattr(mesh, 'faces') and mesh.faces is not None else None
    render_mesh_to_file(verts, faces, str(outdir / "mesh_render.png"), 
                        title=f"Original Mesh: {Path(input_path).stem}")

    return stats


def normalize_and_quantize(input_path: str, outdir: str, bins: int = 1024):
    """Task 2: Normalize, quantize, dequantize, denormalize and measure error."""
    mesh, verts_orig = load_mesh(input_path)
    faces = np.array(mesh.faces) if hasattr(mesh, 'faces') and mesh.faces is not None else None
    
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    
    results = {}
    
    # ========== MIN-MAX NORMALIZATION ==========
    print("\n[MinMax Normalization]")
    norm_mm, meta_mm = normalize_minmax(verts_orig)
    print(f"  Normalized range: [{norm_mm.min():.6f}, {norm_mm.max():.6f}]")
    
    # Save normalized mesh and render
    if faces is not None:
        save_mesh(norm_mm, faces, str(outdir / "normalized_minmax.ply"))
    render_mesh_to_file(norm_mm, faces, str(outdir / "render_normalized_minmax.png"),
                        title="MinMax Normalized")
    
    # Quantize
    quant_mm = quantize(norm_mm, bins)
    print(f"  Quantized range: [{quant_mm.min()}, {quant_mm.max()}]")
    save_vertices_csv(quant_mm, str(outdir / "quantized_minmax.csv"))
    
    # Dequantize
    dequant_mm = dequantize(quant_mm, bins)
    
    # Denormalize (reconstruct)
    recon_mm = denormalize_minmax(dequant_mm, meta_mm)
    if faces is not None:
        save_mesh(recon_mm, faces, str(outdir / "reconstructed_minmax.ply"))
    render_mesh_to_file(recon_mm, faces, str(outdir / "render_reconstructed_minmax.png"),
                        title="MinMax Reconstructed")
    
    # Error metrics
    mse_per_axis_mm, mse_total_mm = mse(verts_orig, recon_mm)
    mae_per_axis_mm, mae_total_mm = mae(verts_orig, recon_mm)
    print(f"  MSE (x,y,z): {mse_per_axis_mm}")
    print(f"  MSE (total): {mse_total_mm:.6e}")
    print(f"  MAE (total): {mae_total_mm:.6e}")
    
    results['minmax'] = {
        'mse_per_axis': mse_per_axis_mm.tolist(),
        'mse_total': float(mse_total_mm),
        'mae_per_axis': mae_per_axis_mm.tolist(),
        'mae_total': float(mae_total_mm)
    }
    
    # ========== UNIT SPHERE NORMALIZATION ==========
    print("\n[UnitSphere Normalization]")
    norm_us, meta_us = normalize_unit_sphere(verts_orig)
    print(f"  Normalized range: [{norm_us.min():.6f}, {norm_us.max():.6f}]")
    
    # Map [-1,1] to [0,1] for quantization
    norm_us_01 = (norm_us + 1.0) / 2.0
    
    if faces is not None:
        save_mesh(norm_us, faces, str(outdir / "normalized_unitsphere.ply"))
    render_mesh_to_file(norm_us, faces, str(outdir / "render_normalized_unitsphere.png"),
                        title="UnitSphere Normalized")
    
    # Quantize
    quant_us = quantize(norm_us_01, bins)
    print(f"  Quantized range: [{quant_us.min()}, {quant_us.max()}]")
    save_vertices_csv(quant_us, str(outdir / "quantized_unitsphere.csv"))
    
    # Dequantize and map back to [-1,1]
    dequant_us_01 = dequantize(quant_us, bins)
    dequant_us = dequant_us_01 * 2.0 - 1.0
    
    # Denormalize (reconstruct)
    recon_us = denormalize_unit_sphere(dequant_us, meta_us)
    if faces is not None:
        save_mesh(recon_us, faces, str(outdir / "reconstructed_unitsphere.ply"))
    render_mesh_to_file(recon_us, faces, str(outdir / "render_reconstructed_unitsphere.png"),
                        title="UnitSphere Reconstructed")
    
    # Error metrics
    mse_per_axis_us, mse_total_us = mse(verts_orig, recon_us)
    mae_per_axis_us, mae_total_us = mae(verts_orig, recon_us)
    print(f"  MSE (x,y,z): {mse_per_axis_us}")
    print(f"  MSE (total): {mse_total_us:.6e}")
    print(f"  MAE (total): {mae_total_us:.6e}")
    
    results['unitsphere'] = {
        'mse_per_axis': mse_per_axis_us.tolist(),
        'mse_total': float(mse_total_us),
        'mae_per_axis': mae_per_axis_us.tolist(),
        'mae_total': float(mae_total_us)
    }
    
    # Render original for comparison
    render_mesh_to_file(verts_orig, faces, str(outdir / "render_original.png"),
                        title="Original Mesh")
    
    # ========== SAVE RESULTS & PLOTS ==========
    save_json(results, str(outdir / "error_metrics.json"))
    
    # Plot comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # MSE per axis
    x = ['x', 'y', 'z']
    axes[0].bar(np.arange(len(x)) - 0.2, mse_per_axis_mm, width=0.4, label='MinMax', alpha=0.8)
    axes[0].bar(np.arange(len(x)) + 0.2, mse_per_axis_us, width=0.4, label='UnitSphere', alpha=0.8)
    axes[0].set_xticks(range(len(x)))
    axes[0].set_xticklabels(x)
    axes[0].set_ylabel('MSE')
    axes[0].set_title('MSE per Axis')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Total MSE comparison
    methods = ['MinMax', 'UnitSphere']
    total_mse = [mse_total_mm, mse_total_us]
    axes[1].bar(methods, total_mse, color=['#1f77b4', '#ff7f0e'], alpha=0.8)
    axes[1].set_ylabel('Total MSE')
    axes[1].set_title('Total MSE Comparison')
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(str(outdir / "error_comparison.png"), dpi=150)
    print(f"\n✓ Saved error comparison plot: {outdir / 'error_comparison.png'}")
    plt.close()
    
    return results


def process_all_models(models_dir: str, outputs_base: str, bins: int = 1024):
    """Process all .obj files in a directory with renders."""
    models_path = Path(models_dir)
    outputs_path = Path(outputs_base)
    
    obj_files = list(models_path.rglob("*.obj"))
    print(f"Found {len(obj_files)} .obj files\n")
    
    for obj_file in obj_files:
        model_name = obj_file.stem
        print("=" * 60)
        print(f"Processing: {model_name}")
        print("=" * 60)
        
        # Task 1: Inspect (with render)
        print("\n[Task 1: Inspection]")
        task1_out = outputs_path / model_name / "task1_inspect"
        inspect_mesh(str(obj_file), str(task1_out))
        
        # Task 2: Normalize (with renders)
        print("\n[Task 2: Normalize & Quantize]")
        task2_out = outputs_path / model_name / "task2_normalize"
        normalize_and_quantize(str(obj_file), str(task2_out), bins)
        
        print(f"\n✓ Completed: {model_name}\n")
    
    print("=" * 60)
    print("All models processed with visualizations!")

def main():
    p = argparse.ArgumentParser(description="Mesh normalization and quantization pipeline")
    p.add_argument("--input", help="Path to .obj/.ply (ignored if --batch)")
    p.add_argument("--outdir", default=str(Path.cwd() / "outputs" / "inspect"), help="Output directory")
    p.add_argument("--task", choices=['inspect', 'normalize'], default='inspect', 
                   help="Task to run: inspect (Task 1) or normalize (Task 2)")
    p.add_argument("--bins", type=int, default=1024, help="Number of quantization bins")
    p.add_argument("--batch", action="store_true", help="Process all models in models/ folder")
    p.add_argument("--models-dir", default="models", help="Models directory for batch mode")
    p.add_argument("--outputs-base", default="outputs", help="Base outputs directory for batch mode")
    args = p.parse_args()
    
    if args.batch:
        process_all_models(args.models_dir, args.outputs_base, args.bins)
    else:
        if not args.input:
            p.error("--input is required unless --batch is specified")
        if args.task == 'inspect':
            inspect_mesh(args.input, args.outdir)
        elif args.task == 'normalize':
            normalize_and_quantize(args.input, args.outdir, args.bins)


if __name__ == "__main__":
    main()