"""
Continual Learning Training Orchestrator.

Coordinates:
  1. Sequential task training across the 5-dataset curriculum
  2. EWC penalty accumulation after each task
  3. Experience replay mixing into current task batches
  4. Evaluation on ALL previous tasks after each epoch
  5. Logging (WandB) and checkpointing

This is the main training entry point.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Dict, List, Optional
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeRemainingColumn
import wandb

from src.models.deepforensics import DeepForensicsVLM
from src.continual.replay_buffer import ReservoirReplayBuffer
from src.continual.ewc import EWCManager
from src.eval.continual_metrics import ContinualMetricsTracker
from src.eval.detection_metrics import evaluate_dataset
from src.data.datasets import TASK_SEQUENCE, METHOD_NAMES

console = Console()


class FocalLoss(nn.Module):
    """
    Focal loss for handling class imbalance (many real, fewer fakes).
    Reference: Lin et al. "Focal Loss for Dense Object Detection" ICCV 2017.
    """
    def __init__(self, gamma: float = 2.0, alpha: float = 0.25):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        p_t = torch.exp(-ce_loss)
        focal_weight = (1 - p_t) ** self.gamma
        if self.alpha > 0:
            alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
            focal_weight = focal_weight * alpha_t
        return (focal_weight * ce_loss).mean()


class ContinualTrainer:
    """
    Trains DeepForensicsVLM sequentially across multiple deepfake datasets.

    Loss = L_task + λ_replay * L_replay + L_ewc
    """

    def __init__(
        self,
        model: DeepForensicsVLM,
        checkpoints_dir: str = "checkpoints",
        buffer_capacity: int = 5000,
        ewc_lambda: float = 5000.0,
        replay_batch_size: int = 16,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
        epochs_per_task: int = 10,
        device: Optional[str] = None,
        use_wandb: bool = True,
        project_name: str = "deepforensics-vlm",
    ):
        self.model = model
        self.checkpoints_dir = Path(checkpoints_dir)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)

        # Continual learning components
        self.replay_buffer = ReservoirReplayBuffer(capacity=buffer_capacity)
        self.ewc_manager = EWCManager(lambda_ewc=ewc_lambda)
        self.metrics_tracker = ContinualMetricsTracker()

        # Training config
        self.replay_batch_size = replay_batch_size
        self.lr = learning_rate
        self.weight_decay = weight_decay
        self.epochs_per_task = epochs_per_task

        # Loss functions
        self.binary_loss_fn = FocalLoss(gamma=2.0, alpha=0.25)
        self.method_loss_fn = nn.CrossEntropyLoss()
        self.replay_loss_fn = nn.CrossEntropyLoss()

        # Logging
        self.use_wandb = use_wandb
        if use_wandb:
            wandb.init(project=project_name, config={
                "buffer_capacity": buffer_capacity,
                "ewc_lambda": ewc_lambda,
                "lr": learning_rate,
                "epochs_per_task": epochs_per_task,
            })

        # Track val datasets for all-task evaluation
        self.val_datasets: Dict[int, object] = {}

    # ------------------------------------------------------------------
    # Main training entry point
    # ------------------------------------------------------------------

    def train_all_tasks(
        self,
        task_configs: List[Dict],  # List of {task_id, train_dataset, val_dataset}
        num_workers: int = 4,
    ):
        """
        Train sequentially across all tasks in the curriculum.

        Args:
            task_configs: List of dicts with keys:
              - task_id: int
              - name: str
              - train_dataset: Dataset
              - val_dataset: Dataset
        """
        for task_config in task_configs:
            task_id = task_config["task_id"]
            task_name = task_config["name"]

            console.rule(f"[bold cyan]Task {task_id}: {task_name}")

            # Store val dataset for later all-task evaluation
            self.val_datasets[task_id] = task_config["val_dataset"]

            # Train this task
            self.train_task(
                task_id=task_id,
                task_name=task_name,
                train_dataset=task_config["train_dataset"],
                val_dataset=task_config["val_dataset"],
                num_workers=num_workers,
            )

        # Final evaluation report
        self._print_final_report()

    # ------------------------------------------------------------------
    # Single-task training
    # ------------------------------------------------------------------

    def train_task(
        self,
        task_id: int,
        task_name: str,
        train_dataset,
        val_dataset,
        num_workers: int = 4,
    ):
        """Train the model on one task, with EWC + replay from previous tasks."""

        train_loader = DataLoader(
            train_dataset,
            batch_size=32,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.epochs_per_task
        )

        best_auc = 0.0

        for epoch in range(self.epochs_per_task):
            self.model.train()
            epoch_losses = {"total": 0, "task": 0, "replay": 0, "ewc": 0}
            n_batches = 0

            with Progress(
                SpinnerColumn(),
                TextColumn(f"[cyan]Task {task_id} | Epoch {epoch+1}/{self.epochs_per_task}"),
                BarColumn(),
                TimeRemainingColumn(),
                console=console,
            ) as progress:
                task_bar = progress.add_task("Training", total=len(train_loader))

                for batch in train_loader:
                    loss, loss_components = self._train_step(
                        batch, task_id, optimizer
                    )

                    for k, v in loss_components.items():
                        epoch_losses[k] += v
                    n_batches += 1

                    progress.advance(task_bar)

            scheduler.step()

            # Log epoch metrics
            avg_losses = {k: v / n_batches for k, v in epoch_losses.items()}
            self._log({
                f"task_{task_id}/loss_total": avg_losses["total"],
                f"task_{task_id}/loss_task": avg_losses["task"],
                f"task_{task_id}/loss_replay": avg_losses["replay"],
                f"task_{task_id}/loss_ewc": avg_losses["ewc"],
                "epoch": epoch + task_id * self.epochs_per_task,
            })

            console.print(
                f"  Epoch {epoch+1}: "
                f"total={avg_losses['total']:.4f} "
                f"task={avg_losses['task']:.4f} "
                f"replay={avg_losses['replay']:.4f} "
                f"ewc={avg_losses['ewc']:.4f}"
            )

        # Evaluate on all tasks seen so far
        self._evaluate_all_tasks(task_id)

        # Post-task: add EWC constraint
        console.print(f"[yellow]Computing EWC Fisher for task {task_id}...")
        self.ewc_manager.add_constraint(self.model, train_dataset, self.device)

        # Save checkpoint
        val_metrics = evaluate_dataset(self.model, DataLoader(val_dataset, batch_size=64), self.device)
        ckpt_path = self.checkpoints_dir / f"task_{task_id}_best.pt"
        self.model.save_checkpoint(
            str(ckpt_path), task_id, self.epochs_per_task, val_metrics
        )

    # ------------------------------------------------------------------
    # Training step
    # ------------------------------------------------------------------

    def _train_step(
        self,
        batch: Dict,
        task_id: int,
        optimizer: torch.optim.Optimizer,
    ):
        optimizer.zero_grad()

        # === Current task forward pass ===
        images = batch["image"].to(self.device)
        freq_maps = batch["freq_map"].to(self.device)
        binary_labels = batch["binary_label"].to(self.device)
        method_labels = batch["method_label"].to(self.device)

        binary_logits, method_logits, features = self.model(images, freq_maps, return_features=True)

        task_loss = (
            self.binary_loss_fn(binary_logits, binary_labels)
            + 0.3 * self.method_loss_fn(method_logits, method_labels)
        )

        # Update prototype memory
        self.model.head.update_prototypes(
            features.detach(), binary_labels, {0: "real", 1: "fake"}
        )

        # Add current batch to replay buffer
        self.replay_buffer.add_batch(
            {k: v.cpu() for k, v in batch.items() if isinstance(v, torch.Tensor)},
            task_id=task_id,
            logits=binary_logits.detach().cpu(),
        )

        # === Replay loss (from previous tasks) ===
        replay_loss = torch.tensor(0.0, device=self.device)
        replay_batch = self.replay_buffer.sample_balanced_batch(
            self.replay_batch_size, exclude_task=task_id
        )
        if replay_batch is not None:
            r_images = replay_batch["image"].to(self.device)
            r_freq = replay_batch["freq_map"].to(self.device)
            r_binary = replay_batch["binary_label"].to(self.device)
            r_method = replay_batch["method_label"].to(self.device)

            r_binary_logits, r_method_logits = self.model(r_images, r_freq)
            replay_loss = (
                self.replay_loss_fn(r_binary_logits, r_binary)
                + 0.3 * self.replay_loss_fn(r_method_logits, r_method)
            )

            # DER++: match soft logits from stored buffer
            if "logits" in replay_batch and replay_batch["logits"] is not None:
                stored_logits = replay_batch["logits"].to(self.device)
                der_loss = F.mse_loss(r_binary_logits, stored_logits[:, :2])
                replay_loss = replay_loss + 0.5 * der_loss

        # === EWC penalty ===
        ewc_loss = self.ewc_manager.total_penalty(self.model)
        if not isinstance(ewc_loss, torch.Tensor):
            ewc_loss = torch.tensor(ewc_loss, device=self.device)

        # === Total loss ===
        total_loss = task_loss + replay_loss + ewc_loss

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        optimizer.step()

        return total_loss.item(), {
            "total": total_loss.item(),
            "task": task_loss.item(),
            "replay": replay_loss.item(),
            "ewc": ewc_loss.item() if isinstance(ewc_loss, torch.Tensor) else ewc_loss,
        }

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def _evaluate_all_tasks(self, current_task_id: int):
        """Evaluate on all tasks seen so far. Tracks the results matrix."""
        self.model.eval()
        console.print(f"\n[bold]Evaluating on all {current_task_id + 1} tasks...")

        for task_id, val_dataset in self.val_datasets.items():
            loader = DataLoader(val_dataset, batch_size=64, num_workers=2)
            metrics = evaluate_dataset(self.model, loader, self.device)

            self.metrics_tracker.update(
                task_trained=current_task_id,
                task_evaluated=task_id,
                accuracy=metrics["accuracy"],
                auc=metrics["auc"],
            )

            self._log({
                f"eval_task_{task_id}/accuracy_after_task_{current_task_id}": metrics["accuracy"],
                f"eval_task_{task_id}/auc_after_task_{current_task_id}": metrics["auc"],
            })

            console.print(
                f"  Task {task_id}: Acc={metrics['accuracy']:.3f} | AUC={metrics['auc']:.3f}"
            )

    def _print_final_report(self):
        """Print final continual learning summary."""
        report = self.metrics_tracker.report()
        console.rule("[bold green]Final Continual Learning Report")
        console.print(f"  Average Accuracy:   {report['average_accuracy']:.3f}")
        console.print(f"  Backward Transfer:  {report['backward_transfer']:.3f}  (negative = forgetting)")
        console.print(f"  Forgetting:         {report['forgetting']:.3f}")
        console.print(f"  Forward Transfer:   {report.get('forward_transfer', 0):.3f}")

        if self.use_wandb:
            wandb.log({f"final/{k}": v for k, v in report.items()})

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _log(self, metrics: Dict):
        if self.use_wandb:
            wandb.log(metrics)
