# Self-Pruning Neural Network on CIFAR-10

I built this project as a simple, honest implementation of self-pruning during training. The idea is straightforward: every weight gets a learnable gate, and the model has to decide which connections are worth keeping.

The code is intentionally compact and readable. It is not trying to be a fancy research framework. It is meant to show that I can build the full loop myself: model, loss, training, evaluation, plots, and saved results.

## What is inside

- `self_pruning_cifar10.py` - the full implementation
- `REPORT.md` - the main write-up for the case study
- `artifacts/results.json` - final metrics in JSON form
- `artifacts/results.csv` - the same results in a table-friendly format
- `artifacts/best_gate_distribution.png` - gate histogram for a sparse run
- `artifacts/lambda_tradeoff.png` - sparsity vs accuracy curve
- `artifacts/best_model_state.pt` - saved checkpoint

## What I tried to show

- I can write a custom PyTorch layer instead of relying only on built-ins.
- I understand how to shape a loss function so it changes model behavior.
- I can run experiments, compare settings, and keep the outputs organized.
- I can explain tradeoffs clearly instead of just reporting a single score.

## Setup

```bash
pip install -r requirements.txt
```

## Reproduce the final run

```bash
python self_pruning_cifar10.py --download --epochs 6 --train-subset 12000 --test-subset 3000 --batch-size 128 --lambdas 0,1e-4,8e-4 --gate-init -4.2 --sparsity-threshold 1e-2
```

## Quick smoke test

```bash
python self_pruning_cifar10.py --use-fake-data --epochs 1 --train-subset 128 --test-subset 64 --batch-size 32 --lambdas 1e-5,5e-5,2e-4
```

## Honest notes

- The accuracy is not the point of the project. The point is the self-pruning behavior and the training setup.
- If I were extending it, I would try a CNN backbone, longer training, and a better pruning schedule.
- I kept the code and outputs in one place so it is easy to review without digging through notebooks.
