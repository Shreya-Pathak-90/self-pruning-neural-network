# Self-Pruning Neural Network - Case Study Report

## 1) Why L1 on sigmoid gates encourages sparsity

Each weight is modulated by a learnable gate:

\[
W_{ij}^{\text{effective}} = W_{ij} \cdot \sigma(s_{ij})
\]

where \(s_{ij}\) is a trainable gate score and \(\sigma(\cdot)\) is sigmoid. The total training objective is:

\[
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}} + \lambda \sum_{l} \|\sigma(S_l)\|_1
\]

Because gate values are non-negative, the L1 term directly penalizes gate magnitude. Larger \(\lambda\) makes non-essential gates expensive, so the optimizer keeps only connections that meaningfully improve classification loss.

## 2) Experimental setup

- Dataset: CIFAR-10 (subset: 12,000 train / 3,000 test)
- Model: MLP with custom `PrunableLinear` layers: 3072 -> 1024 -> 512 -> 10
- Epochs: 6
- Optimizer: Adam
- Sparsity threshold: gate < 1e-2
- Lambdas compared: 0, 1e-4, 8e-4

Run command used:

```bash
python self_pruning_cifar10.py --download --epochs 6 --train-subset 12000 --test-subset 3000 --batch-size 128 --lambdas 0,1e-4,8e-4 --gate-init -4.2 --sparsity-threshold 1e-2
```

## 3) Results

| Lambda | Test Accuracy (%) | Sparsity Level (%) |
| --- | ---: | ---: |
| 0.00e+00 | 26.13 | 0.00 |
| 1.00e-04 | 21.23 | 99.87 |
| 8.00e-04 | 21.50 | 99.93 |

Interpretation:

- \(\lambda = 0\): best accuracy, no pruning pressure.
- \(\lambda > 0\): strong pruning emerges, with a clear sparsity-vs-accuracy tradeoff.
- The model demonstrates self-pruning behavior during training, not as a post-processing step.

## 4) Gate value distribution (required plot)

Representative sparse model gate histogram:

![Final gate distribution](artifacts/best_gate_distribution.png)

## 5) Additional artifact

Lambda tradeoff curve (accuracy and sparsity vs lambda):

![Lambda tradeoff](artifacts/lambda_tradeoff.png)

## 6) Reproducibility outputs

- Metrics JSON: `artifacts/results.json`
- Metrics CSV: `artifacts/results.csv`
- Auto-generated report: `artifacts/report.md`
- Best model checkpoint: `artifacts/best_model_state.pt`
