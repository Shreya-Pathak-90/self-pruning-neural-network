from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

try:
    from torchvision import datasets, transforms
except Exception as exc:  # pragma: no cover - import guard for environments without torchvision
    datasets = None
    transforms = None
    _TORCHVISION_IMPORT_ERROR = exc
else:
    _TORCHVISION_IMPORT_ERROR = None


class PrunableLinear(nn.Module):
    """Linear layer with learnable gates on each individual weight."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        gate_init: float = -1.5,
        gate_noise_std: float = 0.01,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.gate_init = gate_init
        self.gate_noise_std = gate_noise_std

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        if self.bias is not None:
            bound = 1 / self.in_features**0.5
            nn.init.uniform_(self.bias, -bound, bound)
        nn.init.constant_(self.gate_scores, self.gate_init)
        if self.gate_noise_std > 0:
            with torch.no_grad():
                self.gate_scores.add_(torch.randn_like(self.gate_scores) * self.gate_noise_std)

    def gate_values(self) -> torch.Tensor:
        return torch.sigmoid(self.gate_scores)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates = self.gate_values()
        pruned_weights = self.weight * gates
        return F.linear(x, pruned_weights, self.bias)


class SelfPruningMLP(nn.Module):
    def __init__(
        self,
        input_dim: int = 3 * 32 * 32,
        hidden_dims: Sequence[int] = (1024, 512),
        gate_init: float = -1.5,
        gate_noise_std: float = 0.01,
    ) -> None:
        super().__init__()
        layers: List[PrunableLinear] = []
        dims = [input_dim, *hidden_dims, 10]
        for in_features, out_features in zip(dims[:-1], dims[1:]):
            layers.append(
                PrunableLinear(
                    in_features,
                    out_features,
                    gate_init=gate_init,
                    gate_noise_std=gate_noise_std,
                )
            )
        self.layers = nn.ModuleList(layers)

    def prunable_layers(self) -> Iterable[PrunableLinear]:
        return self.layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.flatten(x, start_dim=1)
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        return self.layers[-1](x)

    def sparsity_loss(self) -> torch.Tensor:
        total = torch.zeros((), device=next(self.parameters()).device)
        for layer in self.prunable_layers():
            total = total + layer.gate_values().sum()
        return total

    def gate_values(self) -> torch.Tensor:
        gates = [layer.gate_values().detach().flatten() for layer in self.prunable_layers()]
        return torch.cat(gates)

    def gate_statistics(self, threshold: float = 1e-2) -> dict:
        values = self.gate_values()
        sparsity = (values < threshold).float().mean().item() * 100.0
        active = (values >= threshold).float().sum().item()
        return {
            "sparsity_percent": sparsity,
            "mean_gate": values.mean().item(),
            "min_gate": values.min().item(),
            "max_gate": values.max().item(),
            "num_gates": int(values.numel()),
            "active_gates": int(active),
        }


@dataclass
class RunResult:
    lambda_sparsity: float
    test_accuracy: float
    sparsity_percent: float
    mean_gate: float
    min_gate: float
    max_gate: float
    num_gates: int
    active_gates: int
    model_state: dict
    gate_values: torch.Tensor


def build_dataloaders(
    data_root: Path,
    batch_size: int,
    num_workers: int,
    train_subset: int | None,
    test_subset: int | None,
    download: bool,
    use_fake_data: bool,
) -> tuple[DataLoader, DataLoader]:
    if transforms is None or datasets is None:
        raise RuntimeError(
            "torchvision is required for CIFAR-10 data loading. "
            f"Import error: {_TORCHVISION_IMPORT_ERROR}"
        )

    normalize = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    train_transform = transforms.Compose([transforms.ToTensor(), normalize])
    test_transform = transforms.Compose([transforms.ToTensor(), normalize])

    if use_fake_data:
        train_dataset = datasets.FakeData(
            size=train_subset or 1024,
            image_size=(3, 32, 32),
            num_classes=10,
            transform=train_transform,
        )
        test_dataset = datasets.FakeData(
            size=test_subset or 256,
            image_size=(3, 32, 32),
            num_classes=10,
            transform=test_transform,
        )
    else:
        train_dataset = datasets.CIFAR10(
            root=str(data_root), train=True, download=download, transform=train_transform
        )
        test_dataset = datasets.CIFAR10(
            root=str(data_root), train=False, download=download, transform=test_transform
        )

        if train_subset is not None:
            train_dataset = Subset(train_dataset, range(min(train_subset, len(train_dataset))))
        if test_subset is not None:
            test_dataset = Subset(test_dataset, range(min(test_subset, len(test_dataset))))

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, test_loader


def train_one_lambda(
    lambda_sparsity: float,
    model: SelfPruningMLP,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    sparsity_threshold: float,
) -> RunResult:
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        epoch_ce = 0.0
        epoch_sparse = 0.0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            classification_loss = criterion(logits, labels)
            sparsity_loss = model.sparsity_loss()
            total_loss = classification_loss + lambda_sparsity * sparsity_loss
            total_loss.backward()
            optimizer.step()

            batch_size = images.size(0)
            epoch_loss += total_loss.item() * batch_size
            epoch_ce += classification_loss.item() * batch_size
            epoch_sparse += sparsity_loss.item() * batch_size

        train_size = len(train_loader.dataset)
        print(
            f"lambda={lambda_sparsity:.2e} epoch={epoch + 1}/{epochs} "
            f"loss={epoch_loss / train_size:.4f} ce={epoch_ce / train_size:.4f} "
            f"sparsity={epoch_sparse / train_size:.2f}"
        )

    test_accuracy = evaluate(model, test_loader, device)
    stats = model.gate_statistics(threshold=sparsity_threshold)
    return RunResult(
        lambda_sparsity=lambda_sparsity,
        test_accuracy=test_accuracy,
        sparsity_percent=stats["sparsity_percent"],
        mean_gate=stats["mean_gate"],
        min_gate=stats["min_gate"],
        max_gate=stats["max_gate"],
        num_gates=stats["num_gates"],
        active_gates=stats["active_gates"],
        model_state={k: v.detach().cpu() for k, v in model.state_dict().items()},
        gate_values=model.gate_values().cpu(),
    )


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        predictions = logits.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.numel()
    return 100.0 * correct / max(total, 1)


def save_gate_histogram(gate_values: torch.Tensor, output_path: Path, title: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    values = gate_values.detach().cpu().numpy()

    plt.figure(figsize=(9, 5))
    plt.hist(values, bins=80, color="#2f6fed", alpha=0.88, edgecolor="white")
    plt.title(title)
    plt.xlabel("Gate value")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def save_tradeoff_plot(results: Sequence[RunResult], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lambdas = [item.lambda_sparsity for item in results]
    accuracies = [item.test_accuracy for item in results]
    sparsities = [item.sparsity_percent for item in results]

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(lambdas, accuracies, marker="o", color="#0d9488", label="Test accuracy")
    ax1.set_xscale("log")
    ax1.set_xlabel("Lambda (log scale)")
    ax1.set_ylabel("Test accuracy (%)", color="#0d9488")
    ax1.tick_params(axis="y", labelcolor="#0d9488")

    ax2 = ax1.twinx()
    ax2.plot(lambdas, sparsities, marker="s", color="#b91c1c", label="Sparsity")
    ax2.set_ylabel("Sparsity (%)", color="#b91c1c")
    ax2.tick_params(axis="y", labelcolor="#b91c1c")

    plt.title("Sparsity vs accuracy tradeoff")
    fig.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close(fig)


def write_results_csv(results: Sequence[RunResult], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "lambda",
                "test_accuracy",
                "sparsity_percent",
                "mean_gate",
                "min_gate",
                "max_gate",
                "num_gates",
                "active_gates",
            ]
        )
        for result in results:
            writer.writerow(
                [
                    result.lambda_sparsity,
                    f"{result.test_accuracy:.4f}",
                    f"{result.sparsity_percent:.4f}",
                    f"{result.mean_gate:.6f}",
                    f"{result.min_gate:.6f}",
                    f"{result.max_gate:.6f}",
                    result.num_gates,
                    result.active_gates,
                ]
            )


def write_report(
    results: Sequence[RunResult],
    gate_plot_path: Path,
    tradeoff_plot_path: Path,
    output_path: Path,
    threshold: float,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    best = max(results, key=lambda item: item.test_accuracy)
    representative = select_representative_model(results)
    lines = [
        "# Self-Pruning Neural Network Report",
        "",
        "## Why the sparsity penalty works",
        (
            "Each prunable layer multiplies its weight matrix by sigmoid(gate_scores). "
            "Because the gates are always in [0, 1], adding an L1-style penalty on the gate values "
            "pushes many gates toward 0. When a gate approaches 0, the corresponding weight contribution "
            "is effectively removed from the forward pass, so the model learns to keep only the most useful connections."
        ),
        "",
        "## Results",
        "",
        "| Lambda | Test Accuracy | Sparsity Level (%) |",
        "| --- | ---: | ---: |",
    ]

    for result in results:
        lines.append(
            f"| {result.lambda_sparsity:.2e} | {result.test_accuracy:.2f} | {result.sparsity_percent:.2f} |"
        )

    lines.extend(
        [
            "",
            f"Sparsity is measured as the percentage of gates below threshold {threshold:.1e}.",
            "",
            (
                "The gate histogram below uses a representative sparse model "
                "(highest accuracy among runs with >= 50% sparsity when available). "
                f"The distribution is saved at `{gate_plot_path.as_posix()}`."
            ),
            "",
            "## Gate Distribution",
            "",
            f"![Final gate distribution]({gate_plot_path.as_posix()})",
            "",
            "## Lambda Tradeoff Curve",
            "",
            f"![Lambda tradeoff]({tradeoff_plot_path.as_posix()})",
            "",
            "## Notes",
            "",
            f"Best run: lambda={best.lambda_sparsity:.2e}, accuracy={best.test_accuracy:.2f}%, sparsity={best.sparsity_percent:.2f}%.",
            (
                "Representative sparse run: "
                f"lambda={representative.lambda_sparsity:.2e}, "
                f"accuracy={representative.test_accuracy:.2f}%, "
                f"sparsity={representative.sparsity_percent:.2f}%."
            ),
        ]
    )

    output_path.write_text("\n".join(lines), encoding="utf-8")


def parse_lambdas(values: str) -> List[float]:
    parts = [item.strip() for item in values.split(",") if item.strip()]
    if not parts:
        raise ValueError("At least one lambda value must be provided.")
    return [float(item) for item in parts]


def select_representative_model(results: Sequence[RunResult], min_sparsity: float = 50.0) -> RunResult:
    sparse_candidates = [item for item in results if item.sparsity_percent >= min_sparsity]
    if sparse_candidates:
        return max(sparse_candidates, key=lambda item: item.test_accuracy)
    return max(results, key=lambda item: item.test_accuracy)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a self-pruning MLP on CIFAR-10.")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--lambdas", type=parse_lambdas, default=parse_lambdas("1e-5,5e-5,2e-4"))
    parser.add_argument("--train-subset", type=int, default=20000)
    parser.add_argument("--test-subset", type=int, default=5000)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--use-fake-data", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sparsity-threshold", type=float, default=1e-2)
    parser.add_argument("--gate-init", type=float, default=-1.5)
    parser.add_argument("--gate-noise-std", type=float, default=0.01)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, test_loader = build_dataloaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train_subset=args.train_subset,
        test_subset=args.test_subset,
        download=args.download,
        use_fake_data=args.use_fake_data,
    )

    results: list[RunResult] = []
    for lambda_sparsity in args.lambdas:
        model = SelfPruningMLP(gate_init=args.gate_init, gate_noise_std=args.gate_noise_std)
        result = train_one_lambda(
            lambda_sparsity=lambda_sparsity,
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            sparsity_threshold=args.sparsity_threshold,
        )
        results.append(result)

    best_result = max(results, key=lambda item: (item.test_accuracy, item.sparsity_percent))
    representative_result = select_representative_model(results)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / "results.json"
    results_path.write_text(
        json.dumps(
            [
                {
                    "lambda": item.lambda_sparsity,
                    "test_accuracy": item.test_accuracy,
                    "sparsity_percent": item.sparsity_percent,
                    "mean_gate": item.mean_gate,
                    "min_gate": item.min_gate,
                    "max_gate": item.max_gate,
                    "num_gates": item.num_gates,
                    "active_gates": item.active_gates,
                }
                for item in sorted(results, key=lambda item: item.lambda_sparsity)
            ],
            indent=2,
        ),
        encoding="utf-8",
    )

    csv_path = args.output_dir / "results.csv"
    write_results_csv(sorted(results, key=lambda item: item.lambda_sparsity), csv_path)

    best_plot_path = args.output_dir / "best_gate_distribution.png"
    save_gate_histogram(
        representative_result.gate_values,
        best_plot_path,
        "Final gate value distribution for representative sparse model",
    )

    tradeoff_plot_path = args.output_dir / "lambda_tradeoff.png"
    save_tradeoff_plot(sorted(results, key=lambda item: item.lambda_sparsity), tradeoff_plot_path)

    checkpoint_path = args.output_dir / "best_model_state.pt"
    torch.save(best_result.model_state, checkpoint_path)

    report_path = args.output_dir / "report.md"
    write_report(
        sorted(results, key=lambda item: item.lambda_sparsity),
        best_plot_path,
        tradeoff_plot_path,
        report_path,
        threshold=args.sparsity_threshold,
    )

    print(f"Saved results to {results_path}")
    print(f"Saved CSV to {csv_path}")
    print(f"Saved report to {report_path}")
    print(f"Saved gate histogram to {best_plot_path}")
    print(f"Saved tradeoff plot to {tradeoff_plot_path}")
    print(f"Saved best checkpoint to {checkpoint_path}")
    print(
        "Representative sparse model for histogram: "
        f"lambda={representative_result.lambda_sparsity:.2e}, "
        f"accuracy={representative_result.test_accuracy:.2f}, "
        f"sparsity={representative_result.sparsity_percent:.2f}%"
    )


if __name__ == "__main__":
    main()