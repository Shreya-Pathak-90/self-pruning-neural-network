# Self-Pruning Neural Network Report

## Why the sparsity penalty works
Each prunable layer multiplies its weight matrix by sigmoid(gate_scores). Because the gates are always in [0, 1], adding an L1-style penalty on the gate values pushes many gates toward 0. When a gate approaches 0, the corresponding weight contribution is effectively removed from the forward pass, so the model learns to keep only the most useful connections.

## Results

| Lambda | Test Accuracy | Sparsity Level (%) |
| --- | ---: | ---: |
| 0.00e+00 | 26.13 | 0.00 |
| 1.00e-04 | 21.23 | 99.87 |
| 8.00e-04 | 21.50 | 99.93 |

Sparsity is measured as the percentage of gates below threshold 1.0e-02.

The gate histogram below uses a representative sparse model (highest accuracy among runs with >= 50% sparsity when available). The distribution is saved at `artifacts/best_gate_distribution.png`.

## Gate Distribution

![Final gate distribution](artifacts/best_gate_distribution.png)

## Lambda Tradeoff Curve

![Lambda tradeoff](artifacts/lambda_tradeoff.png)

## Notes

Best run: lambda=0.00e+00, accuracy=26.13%, sparsity=0.00%.
Representative sparse run: lambda=8.00e-04, accuracy=21.50%, sparsity=99.93%.