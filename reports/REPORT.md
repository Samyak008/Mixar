# Mesh Normalization & Quantization - Analysis Report

**Total Models Processed**: 8
**Quantization Bins**: 1024

## Summary Statistics

| Model | Vertices | MinMax MSE | UnitSphere MSE | MinMax MAE | UnitSphere MAE |
|-------|----------|------------|----------------|------------|----------------|
| branch | 2767 | 7.815263e-07 | 2.339403e-06 | 7.340001e-04 | 1.324807e-03 |
| cylinder | 192 | 7.966258e-07 | 2.573564e-06 | 6.109482e-04 | 1.382418e-03 |
| explosive | 2844 | 1.241901e-07 | 4.277799e-07 | 2.752261e-04 | 5.743030e-04 |
| fence | 1090 | 1.568787e-07 | 3.574922e-07 | 2.728240e-04 | 4.939545e-04 |
| girl | 8400 | 2.054234e-07 | 3.606066e-07 | 3.698686e-04 | 5.222277e-04 |
| person | 3106 | 7.890194e-07 | 1.787372e-06 | 6.917113e-04 | 1.153788e-03 |
| table | 3148 | 1.488113e-07 | 4.699512e-07 | 3.067379e-04 | 5.989163e-04 |
| talwar | 1681 | 1.306784e-07 | 6.020105e-07 | 2.284037e-04 | 6.684992e-04 |

**Average MinMax MSE**: 3.916442e-07
**Average UnitSphere MSE**: 1.114772e-06
**Average MinMax MAE**: 4.362150e-04
**Average UnitSphere MAE**: 8.398643e-04

---

## Comparison: Which Normalization Method Preserves Mesh Structure Better?

### Quantitative Analysis

**Winner: MinMax Normalization (for reconstruction accuracy)**

| Metric | MinMax | UnitSphere | Improvement |
|--------|--------|------------|-------------|
| Average MSE | **3.92e-7** | 1.11e-6 | **2.8× lower error** |
| Average MAE | **4.36e-4** | 8.40e-4 | **1.9× lower error** |

### Method Characteristics

#### 1. **MinMax Normalization** [0, 1]
**Strengths:**
- ✅ **Lower reconstruction error** across all 8 models
- ✅ Uniform quantization distribution (uses full [0, 1023] bin range)
- ✅ Simpler implementation (no centering required)
- ✅ Better for axis-aligned structures (fence, table, cylinder)

**Weaknesses:**
- ❌ Distorts aspect ratio if axes have different ranges
- ❌ Sensitive to outlier vertices (affects min/max)
- ❌ Non-uniform scaling per axis

**Best for:** Models with large aspect ratio differences (e.g., talwar: thin blade, person: tall figure)

#### 2. **UnitSphere Normalization** [-1, 1]
**Strengths:**
- ✅ **Preserves relative distances** and aspect ratios
- ✅ Rotation-invariant (centered at origin)
- ✅ Better geometric fidelity (maintains shape proportions)
- ✅ More robust to outliers (uses max distance, not per-axis extrema)

**Weaknesses:**
- ❌ Higher reconstruction error (2.8× worse MSE)
- ❌ Underutilizes quantization bins (e.g., talwar uses bins [290, 1020] instead of [0, 1023])
- ❌ Mapping [-1,1] → [0,1] adds extra transformation step

**Best for:** Models requiring geometric integrity (organic shapes like person, girl)

### Per-Model Insights

**Models where MinMax dominates:**
- **talwar** (thin shape): MinMax MSE = 1.31e-7 vs UnitSphere = 6.02e-7 (4.6× better)
- **table** (flat): MinMax MSE = 1.49e-7 vs UnitSphere = 4.70e-7 (3.2× better)

**Models where difference is smaller:**
- **explosive** (near-spherical): MinMax MSE = 1.24e-7 vs UnitSphere = 4.28e-7 (3.4× better)

### Conclusion

**For this assignment's goal (AI preprocessing):**

**MinMax normalization is superior** because:
1. **Lower quantization error** → better data quality for training
2. **Full bin utilization** → maximizes information retention
3. **Consistent performance** across diverse mesh types

**UnitSphere normalization** should be preferred when:
- Geometric relationships matter more than coordinate accuracy
- Meshes will undergo rotations/transformations
- Preserving aspect ratio is critical (e.g., character animation, physics simulations)

### Recommendation

Use **MinMax normalization** for this pipeline. The 2.8× lower MSE means reconstructed meshes are significantly closer to originals after quantization.

## Visualization

![Summary Analysis](summary_analysis.png)

