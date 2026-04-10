"""
Continual Learning Evaluation Metrics.

Standard metrics from the continual learning literature:
  - Average Accuracy (AA): Final accuracy averaged across all tasks
  - Backward Transfer (BWT): Negative = forgetting, Positive = improvement
  - Forgetting Measure (FM): Average maximum accuracy drop
  - Forward Transfer (FWT): Zero-shot generalization to future tasks

Reference: Lopez-Paz & Ranzato, "Gradient Episodic Memory", NeurIPS 2017
           https://arxiv.org/abs/1706.08840
"""

import numpy as np
from typing import Dict, Optional
import matplotlib.pyplot as plt
import seaborn as sns


class ContinualMetricsTracker:
    """
    Tracks the results matrix R[i, j] = accuracy after training task i,
    evaluated on task j's validation set.

    Shape: (num_tasks, num_tasks) — filled in as training progresses.
    """

    def __init__(self, max_tasks: int = 10):
        self.max_tasks = max_tasks
        # R[i, j] = accuracy after training on task i, evaluated on task j
        self.accuracy_matrix = np.full((max_tasks, max_tasks), np.nan)
        self.auc_matrix = np.full((max_tasks, max_tasks), np.nan)
        self.num_tasks = 0

    def update(
        self,
        task_trained: int,
        task_evaluated: int,
        accuracy: float,
        auc: float,
    ):
        """
        Record evaluation result.

        Args:
            task_trained: Index of the last task trained on.
            task_evaluated: Index of the task being evaluated.
            accuracy: Accuracy on task_evaluated's val set.
            auc: AUROC on task_evaluated's val set.
        """
        self.accuracy_matrix[task_trained, task_evaluated] = accuracy
        self.auc_matrix[task_trained, task_evaluated] = auc
        self.num_tasks = max(self.num_tasks, task_trained + 1)

    # ------------------------------------------------------------------
    # Core metrics
    # ------------------------------------------------------------------

    def average_accuracy(self) -> float:
        """
        Average final accuracy across all tasks.

        AA = (1/T) Σ_{j=0}^{T-1} R[T-1, j]
        """
        T = self.num_tasks
        final_row = self.accuracy_matrix[T - 1, :T]
        return float(np.nanmean(final_row))

    def backward_transfer(self) -> float:
        """
        Average change in accuracy on previous tasks after training new tasks.

        BWT = (1/(T-1)) Σ_{j=0}^{T-2} (R[T-1, j] - R[j, j])

        Negative BWT → forgetting. Positive BWT → learning new tasks improved old ones.
        """
        T = self.num_tasks
        if T < 2:
            return 0.0

        bwt = 0.0
        count = 0
        for j in range(T - 1):
            if not np.isnan(self.accuracy_matrix[T - 1, j]) and not np.isnan(self.accuracy_matrix[j, j]):
                bwt += self.accuracy_matrix[T - 1, j] - self.accuracy_matrix[j, j]
                count += 1

        return float(bwt / count) if count > 0 else 0.0

    def forgetting(self) -> float:
        """
        Average maximum accuracy loss on previous tasks.

        FM = (1/(T-1)) Σ_{j=0}^{T-2} (max_{t∈[j,T-1]} R[t, j]) - R[T-1, j]

        Always >= 0. Higher = more forgetting.
        """
        T = self.num_tasks
        if T < 2:
            return 0.0

        forgetting = 0.0
        count = 0
        for j in range(T - 1):
            col = self.accuracy_matrix[:T, j]
            col = col[~np.isnan(col)]
            if len(col) >= 2:
                max_before_final = col[:-1].max()
                final_acc = col[-1]
                forgetting += max(0.0, max_before_final - final_acc)
                count += 1

        return float(forgetting / count) if count > 0 else 0.0

    def forward_transfer(self, random_baseline: Optional[Dict[int, float]] = None) -> float:
        """
        Average improvement on future tasks (zero-shot transfer).

        FWT = (1/(T-1)) Σ_{j=1}^{T-1} (R[j-1, j] - ã_j)

        where ã_j is the random initialization baseline for task j.
        """
        T = self.num_tasks
        if T < 2:
            return 0.0

        fwt = 0.0
        count = 0
        for j in range(1, T):
            if not np.isnan(self.accuracy_matrix[j - 1, j]):
                baseline = (random_baseline or {}).get(j, 0.5)
                fwt += self.accuracy_matrix[j - 1, j] - baseline
                count += 1

        return float(fwt / count) if count > 0 else 0.0

    def per_task_accuracy(self) -> Dict[int, float]:
        """Final accuracy on each task after all training."""
        T = self.num_tasks
        return {
            j: float(self.accuracy_matrix[T - 1, j])
            for j in range(T)
            if not np.isnan(self.accuracy_matrix[T - 1, j])
        }

    def report(self) -> Dict[str, float]:
        """Return all metrics as a dictionary."""
        return {
            "average_accuracy": self.average_accuracy(),
            "backward_transfer": self.backward_transfer(),
            "forgetting": self.forgetting(),
            "forward_transfer": self.forward_transfer(),
            "per_task_accuracy": self.per_task_accuracy(),
        }

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def plot_accuracy_matrix(
        self,
        task_names: Optional[list] = None,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Plot the accuracy matrix as a heatmap.

        Cell (i, j) = accuracy on task j after training through task i.
        The diagonal shows accuracy right after training on each task.
        Upper triangle = forward transfer; lower triangle = retention.
        """
        T = self.num_tasks
        matrix = self.accuracy_matrix[:T, :T]

        fig, ax = plt.subplots(figsize=(8, 7))
        mask = np.isnan(matrix)

        sns.heatmap(
            matrix,
            annot=True,
            fmt=".2f",
            cmap="RdYlGn",
            vmin=0.5,
            vmax=1.0,
            mask=mask,
            ax=ax,
            linewidths=0.5,
            cbar_kws={"label": "Accuracy"},
        )

        labels = task_names or [f"Task {i}" for i in range(T)]
        ax.set_xticklabels([f"Eval: {l}" for l in labels[:T]], rotation=30, ha="right")
        ax.set_yticklabels([f"Train: {l}" for l in labels[:T]], rotation=0)
        ax.set_title("Continual Learning Accuracy Matrix\n(diagonal = trained on task, others = retention)")

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")

        return fig

    def plot_forgetting_curve(
        self,
        task_idx: int,
        task_name: Optional[str] = None,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Plot accuracy on a specific task over time as more tasks are trained.
        Shows how much is forgotten after each new task.
        """
        T = self.num_tasks
        accuracies = self.accuracy_matrix[:T, task_idx]
        valid_mask = ~np.isnan(accuracies)
        x = np.where(valid_mask)[0]
        y = accuracies[valid_mask]

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(x, y, "o-", color="#E74C3C", linewidth=2, markersize=8)
        ax.axvline(x=task_idx, color="gray", linestyle="--", alpha=0.5, label=f"Task {task_idx} trained")
        ax.fill_between(x, y, y.min(), alpha=0.1, color="#E74C3C")

        ax.set_xlabel("Task Trained")
        ax.set_ylabel("Accuracy")
        ax.set_title(f"Forgetting Curve: {task_name or f'Task {task_idx}'}")
        ax.set_ylim(0.5, 1.05)
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")

        return fig
