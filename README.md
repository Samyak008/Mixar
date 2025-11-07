# Mixar - Mesh Normalization & Quantization

## Assignment: Mesh Data Preprocessing for AI

This project implements normalization, quantization, and error analysis for 3D mesh data - a fundamental preprocessing step for AI models in 3D graphics.

## Project Structure

```
Mixar/
├── src/                    # Source code
│   ├── mesh_pipeline.py    # Main pipeline
│   └── utils.py            # Helper functions
├── models/                 # Input .obj files (8 models)
├── outputs/                # Processed results per model
├── reports/                # Summary analysis
└── scripts/                # Batch processing & reports
```

## Quick Start

1. **Install dependencies**:
   ```powershell
   uv sync
   ```

2. **Process all models**:
   ```powershell
   python src\mesh_pipeline.py --batch
   ```

3. **Generate report**:
   ```powershell
   python scripts\generate_report.py
   ```

## Results

- **8 models processed** (branch, cylinder, explosive, fence, girl, person, table, talwar)
- **Average MinMax MSE**: ~4.5e-7
- **Average UnitSphere MSE**: ~1.3e-6
- See `reports/REPORT.md` for detailed analysis

## Methods Implemented

1. **Min-Max Normalization**: Maps coordinates to [0, 1]
2. **Unit Sphere Normalization**: Fits mesh in unit sphere
3. **Quantization**: Discretizes to 1024 bins
4. **Error Metrics**: MSE & MAE per-axis and total
