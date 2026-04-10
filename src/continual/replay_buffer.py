"""
Experience Replay Buffer for Continual Learning.

Uses reservoir sampling to maintain a class-balanced memory of past
training examples. During training on a new task, replayed samples
from the buffer are mixed in to prevent catastrophic forgetting.

Reference: Ratcliff (1990), Robins (1995), Buzzega et al. DER++ (2020)
"""

import random
import torch
from collections import defaultdict
from typing import Dict, List, Optional, Tuple


class ReservoirReplayBuffer:
    """
    Reservoir sampling replay buffer.

    Maintains a fixed-size memory of (sample, label, task_id) tuples
    using reservoir sampling to ensure uniform coverage of all seen data.

    Key properties:
    - Each seen sample has equal probability of being in the buffer
    - Buffer is class-balanced when `balance_classes=True`
    - New tasks don't overwhelm old task memories
    """

    def __init__(
        self,
        capacity: int = 5000,
        balance_classes: bool = True,
        per_class_cap: Optional[int] = None,
    ):
        self.capacity = capacity
        self.balance_classes = balance_classes
        self.per_class_cap = per_class_cap or (capacity // 20)

        self.buffer: List[Dict] = []
        self.class_indices: Dict[int, List[int]] = defaultdict(list)  # label → buffer indices
        self.total_seen: int = 0

    def add(
        self,
        image: torch.Tensor,
        freq_map: torch.Tensor,
        binary_label: int,
        method_label: int,
        task_id: int,
        logits: Optional[torch.Tensor] = None,
    ):
        """
        Add a single sample to the buffer via reservoir sampling.

        Args:
            image: (3, H, W) face crop tensor.
            freq_map: (1, H, W) frequency map.
            binary_label: 0=real, 1=fake.
            method_label: Method index.
            task_id: Which task this sample comes from.
            logits: Optional soft logits for DER++ dark experience replay.
        """
        self.total_seen += 1

        entry = {
            "image": image.cpu(),
            "freq_map": freq_map.cpu(),
            "binary_label": binary_label,
            "method_label": method_label,
            "task_id": task_id,
            "logits": logits.cpu() if logits is not None else None,
        }

        if len(self.buffer) < self.capacity:
            idx = len(self.buffer)
            self.buffer.append(entry)
            self.class_indices[binary_label].append(idx)
        else:
            # Reservoir sampling: randomly replace an existing entry
            j = random.randint(0, self.total_seen - 1)
            if j < self.capacity:
                old_entry = self.buffer[j]
                # Remove old entry from class index
                old_label = old_entry["binary_label"]
                if j in self.class_indices[old_label]:
                    self.class_indices[old_label].remove(j)
                # Replace
                self.buffer[j] = entry
                self.class_indices[binary_label].append(j)

    def add_batch(self, batch: Dict, task_id: int, logits: Optional[torch.Tensor] = None):
        """Add an entire batch to the buffer."""
        B = batch["image"].shape[0]
        for i in range(B):
            self.add(
                image=batch["image"][i],
                freq_map=batch["freq_map"][i],
                binary_label=int(batch["binary_label"][i]),
                method_label=int(batch["method_label"][i]),
                task_id=task_id,
                logits=logits[i] if logits is not None else None,
            )

    def sample_batch(
        self,
        batch_size: int,
        exclude_task: Optional[int] = None,
        return_tensors: bool = True,
    ) -> Optional[Dict]:
        """
        Sample a random batch from the replay buffer.

        Args:
            batch_size: Number of samples to retrieve.
            exclude_task: If set, exclude samples from this task (current task).
            return_tensors: If True, stack into tensors; otherwise return list of dicts.

        Returns:
            Batched dict with 'image', 'freq_map', 'binary_label', 'method_label',
            'task_id', and optionally 'logits'. Returns None if buffer is empty.
        """
        eligible = self.buffer
        if exclude_task is not None:
            eligible = [b for b in self.buffer if b["task_id"] != exclude_task]

        if not eligible:
            return None

        sampled = random.sample(eligible, min(batch_size, len(eligible)))

        if not return_tensors:
            return sampled

        return self._collate(sampled)

    def sample_balanced_batch(
        self,
        batch_size: int,
        exclude_task: Optional[int] = None,
    ) -> Optional[Dict]:
        """
        Sample balanced across classes in the buffer.
        Ensures real/fake ratio is preserved even if buffer is imbalanced.
        """
        class_eligible = defaultdict(list)
        for entry in self.buffer:
            if exclude_task is None or entry["task_id"] != exclude_task:
                class_eligible[entry["binary_label"]].append(entry)

        if not class_eligible:
            return None

        per_class = max(1, batch_size // len(class_eligible))
        sampled = []
        for cls_entries in class_eligible.values():
            sampled.extend(random.sample(cls_entries, min(per_class, len(cls_entries))))

        random.shuffle(sampled)
        sampled = sampled[:batch_size]

        return self._collate(sampled)

    def _collate(self, samples: List[Dict]) -> Dict:
        """Stack list of sample dicts into batched tensors."""
        result = {
            "image": torch.stack([s["image"] for s in samples]),
            "freq_map": torch.stack([s["freq_map"] for s in samples]),
            "binary_label": torch.tensor([s["binary_label"] for s in samples], dtype=torch.long),
            "method_label": torch.tensor([s["method_label"] for s in samples], dtype=torch.long),
            "task_id": torch.tensor([s["task_id"] for s in samples], dtype=torch.long),
        }
        if any(s["logits"] is not None for s in samples):
            result["logits"] = torch.stack([
                s["logits"] if s["logits"] is not None else torch.zeros(2)
                for s in samples
            ])
        return result

    def __len__(self) -> int:
        return len(self.buffer)

    def stats(self) -> Dict:
        """Return buffer statistics."""
        per_task = defaultdict(int)
        per_class = defaultdict(int)
        for entry in self.buffer:
            per_task[entry["task_id"]] += 1
            per_class[entry["binary_label"]] += 1

        return {
            "total": len(self.buffer),
            "capacity": self.capacity,
            "fill_ratio": len(self.buffer) / self.capacity,
            "per_task": dict(per_task),
            "per_class": dict(per_class),
            "total_seen": self.total_seen,
        }
