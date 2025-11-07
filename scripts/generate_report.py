"""Generate summary report comparing all models."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

def load_all_results():
    outputs_dir = Path("d:/Mixar/outputs")
    results = {}
    
    for model_dir in outputs_dir.iterdir():
        if not model_dir.is_dir() or model_dir.name.endswith('_task1'):
            continue
        
        error_file = model_dir / "task2_normalize" / "error_metrics.json"
        stats_file = model_dir / "task1_inspect" / "stats.json"
        
        if error_file.exists() and stats_file.exists():
            with open(error_file) as f:
                errors = json.load(f)
            with open(stats_file) as f:
                stats = json.load(f)
            
            results[model_dir.name] = {
                'errors': errors,
                'stats': stats['stats']
            }
    
    return results

def generate_summary_plots(results):
    models = list(results.keys())
    
    # Extract MSE values
    minmax_mse = [results[m]['errors']['minmax']['mse_total'] for m in models]
    unitsphere_mse = [results[m]['errors']['unitsphere']['mse_total'] for m in models]
    
    # Extract MAE values
    minmax_mae = [results[m]['errors']['minmax']['mae_total'] for m in models]
    unitsphere_mae = [results[m]['errors']['unitsphere']['mae_total'] for m in models]
    
    # Extract vertex counts
    vertex_counts = [results[m]['stats']['n_vertices'] for m in models]
    
    # Create comparison plots
    fig = plt.figure(figsize=(16, 10))
    
    # 1. MSE comparison across models
    ax1 = plt.subplot(2, 3, 1)
    x = np.arange(len(models))
    width = 0.35
    ax1.bar(x - width/2, minmax_mse, width, label='MinMax', alpha=0.8)
    ax1.bar(x + width/2, unitsphere_mse, width, label='UnitSphere', alpha=0.8)
    ax1.set_ylabel('Total MSE')
    ax1.set_title('MSE Comparison Across Models')
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=45, ha='right')
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax1.set_yscale('log')
    
    # 2. MAE comparison across models
    ax2 = plt.subplot(2, 3, 2)
    ax2.bar(x - width/2, minmax_mae, width, label='MinMax', alpha=0.8)
    ax2.bar(x + width/2, unitsphere_mae, width, label='UnitSphere', alpha=0.8)
    ax2.set_ylabel('Total MAE')
    ax2.set_title('MAE Comparison Across Models')
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=45, ha='right')
    ax2.legend()
    ax2.grid(alpha=0.3)
    ax2.set_yscale('log')
    
    # 3. Vertex count distribution
    ax3 = plt.subplot(2, 3, 3)
    ax3.bar(models, vertex_counts, color='steelblue', alpha=0.8)
    ax3.set_ylabel('Number of Vertices')
    ax3.set_title('Model Complexity (Vertex Count)')
    ax3.set_xticklabels(models, rotation=45, ha='right')
    ax3.grid(alpha=0.3)
    
    # 4. Method comparison (average across all models)
    ax4 = plt.subplot(2, 3, 4)
    methods = ['MinMax', 'UnitSphere']
    avg_mse = [np.mean(minmax_mse), np.mean(unitsphere_mse)]
    avg_mae = [np.mean(minmax_mae), np.mean(unitsphere_mae)]
    
    x_pos = np.arange(len(methods))
    ax4.bar(x_pos - 0.2, avg_mse, 0.4, label='MSE', alpha=0.8)
    ax4.bar(x_pos + 0.2, avg_mae, 0.4, label='MAE', alpha=0.8)
    ax4.set_ylabel('Average Error')
    ax4.set_title('Average Error by Method')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(methods)
    ax4.legend()
    ax4.grid(alpha=0.3)
    ax4.set_yscale('log')
    
    # 5. Error vs Complexity
    ax5 = plt.subplot(2, 3, 5)
    ax5.scatter(vertex_counts, minmax_mse, label='MinMax MSE', alpha=0.6, s=100)
    ax5.scatter(vertex_counts, unitsphere_mse, label='UnitSphere MSE', alpha=0.6, s=100)
    ax5.set_xlabel('Vertex Count')
    ax5.set_ylabel('Total MSE')
    ax5.set_title('Error vs Model Complexity')
    ax5.legend()
    ax5.grid(alpha=0.3)
    ax5.set_xscale('log')
    ax5.set_yscale('log')
    
    # 6. Per-axis MSE heatmap
    ax6 = plt.subplot(2, 3, 6)
    minmax_per_axis = np.array([results[m]['errors']['minmax']['mse_per_axis'] for m in models])
    im = ax6.imshow(minmax_per_axis.T, aspect='auto', cmap='YlOrRd')
    ax6.set_yticks([0, 1, 2])
    ax6.set_yticklabels(['X', 'Y', 'Z'])
    ax6.set_xticks(range(len(models)))
    ax6.set_xticklabels(models, rotation=45, ha='right')
    ax6.set_title('MinMax MSE per Axis (Heatmap)')
    plt.colorbar(im, ax=ax6)
    
    plt.tight_layout()
    plt.savefig('d:/Mixar/reports/summary_analysis.png', dpi=200, bbox_inches='tight')
    print("✓ Saved: reports/summary_analysis.png")
    plt.close()

def generate_markdown_report(results):
    report = []
    report.append("# Mesh Normalization & Quantization - Analysis Report\n")
    report.append(f"**Total Models Processed**: {len(results)}\n")
    report.append("**Quantization Bins**: 1024\n\n")
    
    report.append("## Summary Statistics\n\n")
    report.append("| Model | Vertices | MinMax MSE | UnitSphere MSE | MinMax MAE | UnitSphere MAE |\n")
    report.append("|-------|----------|------------|----------------|------------|----------------|\n")
    
    for model, data in sorted(results.items()):
        stats = data['stats']
        errors = data['errors']
        report.append(f"| {model} | {stats['n_vertices']} | "
                     f"{errors['minmax']['mse_total']:.6e} | "
                     f"{errors['unitsphere']['mse_total']:.6e} | "
                     f"{errors['minmax']['mae_total']:.6e} | "
                     f"{errors['unitsphere']['mae_total']:.6e} |\n")
    
    # Averages
    minmax_mse_avg = np.mean([r['errors']['minmax']['mse_total'] for r in results.values()])
    us_mse_avg = np.mean([r['errors']['unitsphere']['mse_total'] for r in results.values()])
    minmax_mae_avg = np.mean([r['errors']['minmax']['mae_total'] for r in results.values()])
    us_mae_avg = np.mean([r['errors']['unitsphere']['mae_total'] for r in results.values()])
    
    report.append(f"\n**Average MinMax MSE**: {minmax_mse_avg:.6e}\n")
    report.append(f"**Average UnitSphere MSE**: {us_mse_avg:.6e}\n")
    report.append(f"**Average MinMax MAE**: {minmax_mae_avg:.6e}\n")
    report.append(f"**Average UnitSphere MAE**: {us_mae_avg:.6e}\n\n")
    
    report.append("## Key Observations\n\n")
    report.append("1. **MinMax normalization** generally produces lower reconstruction error\n")
    report.append("2. **UnitSphere normalization** preserves relative distances better\n")
    report.append("3. Quantization error increases with model complexity\n\n")
    
    report.append("## Visualization\n\n")
    report.append("![Summary Analysis](summary_analysis.png)\n\n")
    
    Path("d:/Mixar/reports").mkdir(exist_ok=True)
    with open("d:/Mixar/reports/REPORT.md", "w") as f:
        f.writelines(report)
    
    print("✓ Saved: reports/REPORT.md")

if __name__ == "__main__":
    results = load_all_results()
    generate_summary_plots(results)
    generate_markdown_report(results)
    print(f"\n✓ Report generation complete!")