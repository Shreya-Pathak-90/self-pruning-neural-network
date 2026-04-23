# Self-Pruning Neural Network Report

## Short explanation

The model uses sigmoid gates on every weight. I added an L1 penalty on those gates so the network is pushed to keep only the parts that really matter. That is what creates the pruning behavior during training.

## Results

| Lambda | Test Accuracy | Sparsity Level (%) |
| --- | ---: | ---: |
| 0.00e+00 | 26.13 | 0.00 |
| 1.00e-04 | 21.23 | 99.87 |
| 8.00e-04 | 21.50 | 99.93 |

Sparsity is measured as the percentage of gates below threshold 1.0e-02.

The histogram below uses the sparse run that was most useful to show the effect clearly.

## Gate Distribution

![Final gate distribution](artifacts/best_gate_distribution.png)

## Lambda Tradeoff Curve

![Lambda tradeoff](artifacts/lambda_tradeoff.png)

## Notes

Best run by accuracy: lambda=0.00e+00, accuracy=26.13%, sparsity=0.00%.
Sparse representative run: lambda=8.00e-04, accuracy=21.50%, sparsity=99.93%.