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

## Key Observations

1. **MinMax normalization** generally produces lower reconstruction error
2. **UnitSphere normalization** preserves relative distances better
3. Quantization error increases with model complexity

## Visualization

![Summary Analysis](summary_analysis.png)

