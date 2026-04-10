"""
Per-task detection metrics for deepfake forensics evaluation.

Metrics:
  - AUROC (Area Under ROC Curve) — primary metric
  - Average Precision (AP / mAP)
  - Equal Error Rate (EER)
  - Accuracy at threshold 0.5
  - Per-method attribution accuracy
  - Confusion matrix
"""

import torch
import numpy as np
from torch.utils.data import DataLoader
from typing import Dict, Optional
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_curve,
)
import matplotlib.pyplot as plt
import seaborn as sns


def compute_eer(labels: np.ndarray, scores: np.ndarray) -> float:
    """
    Compute Equal Error Rate (EER).

    EER = point where False Acceptance Rate = False Rejection Rate.
    Lower EER = better system.
    """
    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr = 1 - tpr
    # Find crossover point
    eer_idx = np.nanargmin(np.abs(fnr - fpr))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
    return eer


@torch.no_grad()
def evaluate_dataset(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: str,
    verbose: bool = False,
) -> Dict[str, float]:
    """
    Evaluate model on a dataset.

    Returns:
        Dict with 'accuracy', 'auc', 'ap', 'eer', 'method_accuracy'.
    """
    model.eval()

    all_binary_probs = []
    all_binary_labels = []
    all_method_preds = []
    all_method_labels = []

    for batch in dataloader:
        images = batch["image"].to(device)
        freq_maps = batch["freq_map"].to(device)
        binary_labels = batch["binary_label"]
        method_labels = batch["method_label"]

        binary_logits, method_logits = model(images, freq_maps)

        binary_probs = torch.softmax(binary_logits, dim=-1)[:, 1].cpu().numpy()
        method_preds = method_logits.argmax(dim=-1).cpu().numpy()

        all_binary_probs.extend(binary_probs.tolist())
        all_binary_labels.extend(binary_labels.numpy().tolist())
        all_method_preds.extend(method_preds.tolist())
        all_method_labels.extend(method_labels.numpy().tolist())

    all_binary_probs = np.array(all_binary_probs)
    all_binary_labels = np.array(all_binary_labels)
    all_method_preds = np.array(all_method_preds)
    all_method_labels = np.array(all_method_labels)

    binary_preds = (all_binary_probs > 0.5).astype(int)

    # Handle edge case: only one class
    if len(np.unique(all_binary_labels)) < 2:
        auc = 0.5
        ap = 0.5
        eer = 0.5
    else:
        auc = roc_auc_score(all_binary_labels, all_binary_probs)
        ap = average_precision_score(all_binary_labels, all_binary_probs)
        eer = compute_eer(all_binary_labels, all_binary_probs)

    accuracy = (binary_preds == all_binary_labels).mean()
    method_accuracy = (all_method_preds == all_method_labels).mean()

    # Per-class accuracy
    tp = ((binary_preds == 1) & (all_binary_labels == 1)).sum()
    tn = ((binary_preds == 0) & (all_binary_labels == 0)).sum()
    fp = ((binary_preds == 1) & (all_binary_labels == 0)).sum()
    fn = ((binary_preds == 0) & (all_binary_labels == 1)).sum()

    tpr = tp / (tp + fn + 1e-8)  # Sensitivity / Recall
    tnr = tn / (tn + fp + 1e-8)  # Specificity
    fpr = fp / (fp + tn + 1e-8)

    results = {
        "accuracy": float(accuracy),
        "auc": float(auc),
        "ap": float(ap),
        "eer": float(eer),
        "method_accuracy": float(method_accuracy),
        "tpr": float(tpr),
        "tnr": float(tnr),
        "fpr_at_0.5": float(fpr),
        "n_samples": len(all_binary_labels),
    }

    if verbose:
        print(f"\n  Accuracy: {accuracy:.4f} | AUC: {auc:.4f} | AP: {ap:.4f} | EER: {eer:.4f}")
        print(f"  TPR: {tpr:.4f} | TNR: {tnr:.4f} | Method Acc: {method_accuracy:.4f}")

    return results


def plot_roc_curves(
    results_per_task: Dict[str, Dict],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot ROC curves for multiple tasks on the same figure.

    Args:
        results_per_task: {task_name: {'labels': np.array, 'scores': np.array}}
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(results_per_task)))

    for (task_name, data), color in zip(results_per_task.items(), colors):
        fpr, tpr, _ = roc_curve(data["labels"], data["scores"])
        auc = roc_auc_score(data["labels"], data["scores"])
        ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{task_name} (AUC={auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random")
    ax.fill_between([0, 1], [0, 1], alpha=0.05, color="gray")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves per Dataset/Task", fontsize=14)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.01])

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_confusion_matrix(
    labels: np.ndarray,
    preds: np.ndarray,
    class_names: Optional[list] = None,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot normalized confusion matrix."""
    cm = confusion_matrix(labels, preds, normalize="true")
    class_names = class_names or ["Real", "Fake"]

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        cbar_kws={"label": "Normalized Count"},
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (Normalized)")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def cross_dataset_evaluation(
    model: torch.nn.Module,
    datasets: Dict[str, object],
    device: str,
    batch_size: int = 64,
) -> Dict[str, Dict]:
    """
    Evaluate model on multiple datasets (cross-dataset generalization).

    Generates a table showing how well the model trained on one dataset
    generalizes to others — critical for real-world deployment.
    """
    results = {}
    for dataset_name, dataset in datasets.items():
        loader = DataLoader(dataset, batch_size=batch_size, num_workers=2)
        metrics = evaluate_dataset(model, loader, device)
        results[dataset_name] = metrics
        print(f"  {dataset_name:20s}: AUC={metrics['auc']:.3f} | EER={metrics['eer']:.3f}")

    return results
