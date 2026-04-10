"""
Elastic Weight Consolidation (EWC) for Continual Learning.

EWC prevents catastrophic forgetting by adding a quadratic penalty to the
loss that discourages changing parameters important for previous tasks.

The importance of each parameter is estimated via the diagonal of the
Fisher Information Matrix (FIM), computed on the previous task's data.

Reference: Kirkpatrick et al., "Overcoming catastrophic forgetting in
neural networks", PNAS 2017. https://arxiv.org/abs/1612.00796
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Dict, List, Optional
from copy import deepcopy


class EWC:
    """
    Elastic Weight Consolidation.

    After training on task T, compute:
      1. Optimal parameters θ* (saved as means)
      2. Fisher information matrix diagonal F_i (importance per param)

    When training on task T+1, add penalty:
      L_EWC = Σ_i (F_i / 2) * (θ_i - θ*_i)²
    """

    def __init__(
        self,
        model: nn.Module,
        dataset,
        device: str,
        n_samples: int = 1000,
        batch_size: int = 32,
    ):
        self.device = device
        self._means: Dict[str, torch.Tensor] = {}
        self._fisher: Dict[str, torch.Tensor] = {}

        # Compute Fisher info and save current parameters
        self._compute_fisher(model, dataset, n_samples, batch_size)

    def _compute_fisher(
        self,
        model: nn.Module,
        dataset,
        n_samples: int,
        batch_size: int,
    ):
        """
        Compute diagonal Fisher Information Matrix via empirical expectation
        of squared gradients at the current parameters.
        """
        model.eval()

        # Initialize Fisher accumulators
        fisher = {
            n: torch.zeros_like(p, device=self.device)
            for n, p in model.named_parameters()
            if p.requires_grad
        }

        # Save current parameter values as the "optimal" point
        means = {
            n: p.data.clone().to(self.device)
            for n, p in model.named_parameters()
            if p.requires_grad
        }

        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)
        processed = 0

        for batch in loader:
            if processed >= n_samples:
                break

            images = batch["image"].to(self.device)
            freq_maps = batch["freq_map"].to(self.device)

            model.zero_grad()

            binary_logits, _ = model(images, freq_maps)

            # For Fisher: use log-probability of the predicted class (MLE)
            log_probs = F.log_softmax(binary_logits, dim=-1)
            # Sample from the model's own distribution (empirical Fisher)
            sampled_labels = torch.multinomial(
                torch.softmax(binary_logits, dim=-1), num_samples=1
            ).squeeze(-1)

            loss = F.nll_loss(log_probs, sampled_labels)
            loss.backward()

            for n, p in model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    fisher[n] += (p.grad.detach() ** 2) * images.shape[0]

            processed += images.shape[0]

        # Normalize by number of processed samples
        for n in fisher:
            fisher[n] /= processed

        self._fisher = fisher
        self._means = means

        model.train()
        print(f"[EWC] Fisher computed on {processed} samples.")

    def penalty(self, model: nn.Module, lambda_ewc: float = 5000.0) -> torch.Tensor:
        """
        Compute the EWC regularization penalty.

        Args:
            model: Current model (parameters may have changed from θ*).
            lambda_ewc: Importance weight for the penalty.

        Returns:
            Scalar penalty tensor (to be added to the task loss).
        """
        loss = torch.tensor(0.0, device=self.device)

        for n, p in model.named_parameters():
            if n in self._fisher and p.requires_grad:
                fisher = self._fisher[n]
                mean = self._means[n]
                penalty = fisher * (p - mean) ** 2
                loss = loss + penalty.sum()

        return (lambda_ewc / 2.0) * loss

    def importance_summary(self, top_k: int = 10) -> List[Dict]:
        """Return the top-K most important parameters by Fisher value."""
        params = []
        for name, fisher in self._fisher.items():
            params.append({
                "name": name,
                "mean_fisher": fisher.mean().item(),
                "max_fisher": fisher.max().item(),
                "num_params": fisher.numel(),
            })
        params.sort(key=lambda x: x["mean_fisher"], reverse=True)
        return params[:top_k]


class EWCManager:
    """
    Manages multiple EWC constraints across all past tasks.

    Usage:
        manager = EWCManager()
        # After task 0:
        manager.add_constraint(model, task0_dataset, device)
        # During task 1 training:
        ewc_loss = manager.total_penalty(model)
    """

    def __init__(self, lambda_ewc: float = 5000.0):
        self.lambda_ewc = lambda_ewc
        self.constraints: List[EWC] = []

    def add_constraint(
        self,
        model: nn.Module,
        dataset,
        device: str,
        n_samples: int = 1000,
    ):
        """Compute and store an EWC constraint for the current task."""
        constraint = EWC(model, dataset, device, n_samples=n_samples)
        self.constraints.append(constraint)
        print(f"[EWCManager] Added constraint #{len(self.constraints)}")

    def total_penalty(self, model: nn.Module) -> torch.Tensor:
        """
        Compute the sum of EWC penalties from all past task constraints.

        Returns scalar tensor to add to the training loss.
        """
        if not self.constraints:
            return torch.tensor(0.0)

        total = sum(c.penalty(model, self.lambda_ewc) for c in self.constraints)
        return total

    def __len__(self):
        return len(self.constraints)
