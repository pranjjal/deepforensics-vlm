"""
Multi-task attribution head for DeepForensics-VLM.

Two prediction tasks:
  1. Binary detection: Real (0) vs. Fake (1)
  2. Method attribution: Which specific generation method was used?

Also maintains a prototype memory for continual learning —
class prototypes are used for nearest-neighbor classification
as an alternative to the linear head.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple

from src.data.datasets import NUM_METHODS, METHOD_NAMES


class BinaryDetectionHead(nn.Module):
    """Simple MLP for real/fake binary classification."""

    def __init__(self, embed_dim: int = 768, hidden_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)  # (B, 2)


class MethodAttributionHead(nn.Module):
    """
    MLP for multi-class attribution — which deepfake method was used?

    Supports dynamic expansion via `expand_output()` when a new method
    is introduced in a new continual learning task.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        hidden_dim: int = 512,
        num_classes: int = NUM_METHODS,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        self.shared = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        h = self.shared(features)
        return self.classifier(h)  # (B, num_classes)

    def expand_output(self, new_num_classes: int):
        """
        Expand the output layer to accommodate new methods.
        Old neuron weights are preserved (non-destructive expansion).
        """
        if new_num_classes <= self.num_classes:
            return

        old_classifier = self.classifier
        self.classifier = nn.Linear(self.hidden_dim, new_num_classes)

        # Copy existing weights
        with torch.no_grad():
            self.classifier.weight[: self.num_classes] = old_classifier.weight
            self.classifier.bias[: self.num_classes] = old_classifier.bias

        self.num_classes = new_num_classes
        print(f"[AttributionHead] Expanded output: {self.num_classes - (new_num_classes - self.num_classes)} → {new_num_classes}")


class PrototypeMemory(nn.Module):
    """
    Stores class prototypes (mean feature vectors) for each method.

    Enables nearest-prototype classification — useful when linear head
    suffers from task interference in continual learning.
    """

    def __init__(self, embed_dim: int = 768):
        super().__init__()
        self.embed_dim = embed_dim
        self.prototypes: Dict[str, nn.Parameter] = nn.ParameterDict()
        self.class_counts: Dict[str, int] = {}

    def update_prototype(self, class_name: str, features: torch.Tensor):
        """
        Online prototype update using running mean.

        Args:
            class_name: Human-readable class identifier.
            features: (B, D) feature batch for this class.
        """
        new_mean = features.detach().mean(dim=0)
        count = features.shape[0]

        if class_name not in self.prototypes:
            self.prototypes[class_name] = nn.Parameter(new_mean, requires_grad=False)
            self.class_counts[class_name] = count
        else:
            old_count = self.class_counts[class_name]
            old_proto = self.prototypes[class_name].data
            # Weighted average
            updated = (old_proto * old_count + new_mean * count) / (old_count + count)
            self.prototypes[class_name].data = updated
            self.class_counts[class_name] += count

    def classify(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Nearest-prototype classification.

        Returns:
            (class_indices, distances) tensors of shape (B,).
        """
        if not self.prototypes:
            raise RuntimeError("No prototypes stored yet.")

        proto_names = list(self.prototypes.keys())
        proto_matrix = torch.stack([self.prototypes[k] for k in proto_names])  # (C, D)

        # Cosine similarity
        features_norm = F.normalize(features, dim=-1)              # (B, D)
        proto_norm = F.normalize(proto_matrix, dim=-1)             # (C, D)
        similarities = features_norm @ proto_norm.T                # (B, C)

        best_idx = similarities.argmax(dim=-1)   # (B,)
        best_sim = similarities.max(dim=-1).values  # (B,)

        return best_idx, best_sim, proto_names

    def get_prototype_matrix(self):
        """Returns (C, D) matrix of all stored prototypes."""
        if not self.prototypes:
            return None
        return torch.stack(list(self.prototypes.values()))


class AttributionHead(nn.Module):
    """
    Full attribution head combining binary detection + method attribution
    + prototype memory.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        num_methods: int = NUM_METHODS,
        binary_hidden: int = 256,
        method_hidden: int = 512,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.binary_head = BinaryDetectionHead(embed_dim, binary_hidden, dropout)
        self.method_head = MethodAttributionHead(embed_dim, method_hidden, num_methods, dropout)
        self.prototype_memory = PrototypeMemory(embed_dim)

    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            features: (B, embed_dim) from encoder.
        Returns:
            binary_logits: (B, 2)
            method_logits: (B, num_methods)
        """
        binary_logits = self.binary_head(features)
        method_logits = self.method_head(features)
        return binary_logits, method_logits

    def update_prototypes(self, features: torch.Tensor, labels: torch.Tensor, label_names: Dict[int, str]):
        """Update prototypes for each class in the current batch."""
        for label_id in labels.unique():
            label_id = label_id.item()
            class_name = label_names.get(label_id, str(label_id))
            mask = labels == label_id
            class_features = features[mask]
            self.prototype_memory.update_prototype(class_name, class_features)

    def predict(
        self,
        features: torch.Tensor,
        use_prototypes: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Full prediction including confidence scores.

        Returns dict with:
          - binary_probs: (B, 2)
          - method_probs: (B, num_methods)
          - is_fake: (B,) boolean
          - fake_confidence: (B,) float
        """
        binary_logits, method_logits = self.forward(features)
        binary_probs = torch.softmax(binary_logits, dim=-1)
        method_probs = torch.softmax(method_logits, dim=-1)

        return {
            "binary_probs": binary_probs,
            "method_probs": method_probs,
            "is_fake": binary_probs[:, 1] > 0.5,
            "fake_confidence": binary_probs[:, 1],
            "predicted_method": method_probs.argmax(dim=-1),
        }
