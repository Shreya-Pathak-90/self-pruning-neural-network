# Self-Pruning Neural Network on CIFAR-10

This repository implements a self-pruning feed-forward neural network where each weight has a learnable gate. During training, the model optimizes both classification performance and gate sparsity.

## Why this project is relevant for AI Engineering

- Custom PyTorch layer engineering (`PrunableLinear`)
- Custom training objective (`CrossEntropy + lambda * L1(gates)`)
- End-to-end experiment loop, metrics tracking, and artifact generation
- Practical analysis of sparsity vs accuracy tradeoff

## Repository structure

- `self_pruning_cifar10.py`: complete implementation (model, training, eval, reporting)
- `REPORT.md`: final case-study write-up
- `artifacts/results.json`: machine-readable experiment results
- `artifacts/results.csv`: tabular results
- `artifacts/best_gate_distribution.png`: gate histogram plot
- `artifacts/lambda_tradeoff.png`: tradeoff curve
- `artifacts/best_model_state.pt`: checkpoint

## Setup

```bash
pip install -r requirements.txt
```

## Run (reproduce final submission)

```bash
python self_pruning_cifar10.py --download --epochs 6 --train-subset 12000 --test-subset 3000 --batch-size 128 --lambdas 0,1e-4,8e-4 --gate-init -4.2 --sparsity-threshold 1e-2
```

## Quick smoke test

```bash
python self_pruning_cifar10.py --use-fake-data --epochs 1 --train-subset 128 --test-subset 64 --batch-size 32 --lambdas 1e-5,5e-5,2e-4
```

## Notes

- For stronger CIFAR-10 accuracy, train longer and/or use larger subsets.
- This implementation prioritizes transparent self-pruning dynamics and reproducibility.
