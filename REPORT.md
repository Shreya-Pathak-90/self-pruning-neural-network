# Self-Pruning Neural Network - Case Study Report

## What I built

I built a small MLP for CIFAR-10 where every weight is paired with a learnable gate. The point was not to squeeze out the highest possible accuracy. The point was to make the network learn which connections are worth keeping while it trains.

## Why the gate penalty works

Each weight is multiplied by a sigmoid gate:

\[
W_{ij}^{\text{effective}} = W_{ij} \cdot \sigma(s_{ij})
\]

where \(s_{ij}\) is the trainable gate score. The total objective is:

\[
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}} + \lambda \sum_{l} \|\sigma(S_l)\|_1
\]

The reason this pushes sparsity is pretty simple: if the gate is small, it contributes less to the forward pass, and the L1 penalty keeps rewarding smaller values. Once that pattern starts, the optimizer naturally prefers a smaller set of useful connections instead of keeping everything active.

## Setup

- Dataset: CIFAR-10, using a 12,000 / 3,000 train-test split for the final run
- Model: MLP with custom `PrunableLinear` layers: 3072 -> 1024 -> 512 -> 10
- Optimizer: Adam
- Epochs: 6
- Sparsity threshold: gate < 1e-2
- Lambda values tested: 0, 1e-4, 8e-4

Run used for the final artifact generation:

```bash
python self_pruning_cifar10.py --download --epochs 6 --train-subset 12000 --test-subset 3000 --batch-size 128 --lambdas 0,1e-4,8e-4 --gate-init -4.2 --sparsity-threshold 1e-2
```

## Results

| Lambda | Test Accuracy (%) | Sparsity Level (%) |
| --- | ---: | ---: |
| 0.00e+00 | 26.13 | 0.00 |
| 1.00e-04 | 21.23 | 99.87 |
| 8.00e-04 | 21.50 | 99.93 |

## What the results say

- With \(\lambda = 0\), the model keeps all gates active and gets the best accuracy.
- With non-zero \(\lambda\), the gates collapse hard toward zero, which gives very high sparsity.
- The tradeoff is visible and expected: more pruning means lower accuracy on this small setup.
- I would not present the accuracy as impressive. I would present the self-pruning behavior as the main result.

## Gate distribution

The histogram below is from the sparse representative run and shows the final gate values.

![Final gate distribution](artifacts/best_gate_distribution.png)

## Lambda tradeoff curve

This plot shows the sparsity-accuracy trend across the tested lambda values.

![Lambda tradeoff](artifacts/lambda_tradeoff.png)

## Files you can check

- Metrics JSON: `artifacts/results.json`
- Metrics CSV: `artifacts/results.csv`
- Auto-generated report: `artifacts/report.md`
- Best model checkpoint: `artifacts/best_model_state.pt`

## If I had more time

- Try the same idea with a CNN instead of an MLP.
- Tune the gate initialization and pruning threshold more carefully.
- Train longer so the accuracy moves up while keeping the pruning behavior.
