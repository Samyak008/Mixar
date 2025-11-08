"""Run all bonus task experiments."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from test_invariance import test_normalization_invariance
from compare_quantization import compare_quantization_methods

def main():
    # Discover all .obj files in the models directory and run experiments on each
    models_dir = Path(__file__).parent.parent / "models"
    obj_files = sorted(models_dir.rglob("*.obj"))

    if not obj_files:
        print(f"No .obj files found in {models_dir.resolve()}")
        return

    for obj_path in obj_files:
        model = obj_path.stem
        print(f"\n{'='*60}")
        print(f"BONUS TASK: {model}")
        print('='*60)

        mesh_path = str(obj_path)

        # Part A: Invariance test
        print("\n[Part A: Rotation/Translation Invariance]")
        test_normalization_invariance(mesh_path, f"outputs_bonus/{model}/invariance", n_versions=5)

        # Part B: Adaptive quantization
        print("\n[Part B: Adaptive Quantization]")
        compare_quantization_methods(mesh_path, f"outputs_bonus/{model}/adaptive")
    
    print("\n" + "="*60)
    print("✓ Bonus task complete! Check outputs_bonus/")

if __name__ == "__main__":
    main()