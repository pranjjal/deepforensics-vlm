"""
Unit tests for continual learning metrics.
Run with: pytest tests/ -v
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.eval.continual_metrics import ContinualMetricsTracker
from src.continual.replay_buffer import ReservoirReplayBuffer
import torch


class TestContinualMetrics:
    def _build_tracker_2tasks(self):
        """Simulate 2-task training."""
        tracker = ContinualMetricsTracker(max_tasks=5)
        # After task 0 training
        tracker.update(task_trained=0, task_evaluated=0, accuracy=0.92, auc=0.96)
        # After task 1 training
        tracker.update(task_trained=1, task_evaluated=0, accuracy=0.85, auc=0.91)  # forgetting
        tracker.update(task_trained=1, task_evaluated=1, accuracy=0.90, auc=0.94)
        return tracker

    def test_average_accuracy(self):
        tracker = self._build_tracker_2tasks()
        aa = tracker.average_accuracy()
        expected = (0.85 + 0.90) / 2
        assert abs(aa - expected) < 0.001

    def test_backward_transfer(self):
        tracker = self._build_tracker_2tasks()
        bwt = tracker.backward_transfer()
        # Task 0: 0.85 - 0.92 = -0.07 (forgetting)
        expected = (0.85 - 0.92) / 1
        assert abs(bwt - expected) < 0.001

    def test_forgetting(self):
        tracker = self._build_tracker_2tasks()
        fm = tracker.forgetting()
        # max was 0.92, final is 0.85
        expected = 0.92 - 0.85
        assert abs(fm - expected) < 0.001

    def test_no_forgetting(self):
        """Perfect retention should give forgetting = 0."""
        tracker = ContinualMetricsTracker(max_tasks=5)
        tracker.update(0, 0, 0.90, 0.94)
        tracker.update(1, 0, 0.90, 0.94)  # same accuracy: no forgetting
        tracker.update(1, 1, 0.88, 0.92)
        assert tracker.forgetting() < 0.001

    def test_per_task_accuracy(self):
        tracker = self._build_tracker_2tasks()
        per_task = tracker.per_task_accuracy()
        assert per_task[0] == 0.85
        assert per_task[1] == 0.90


class TestReplayBuffer:
    def test_add_and_sample(self):
        buf = ReservoirReplayBuffer(capacity=100)
        for i in range(50):
            buf.add(
                image=torch.randn(3, 224, 224),
                freq_map=torch.randn(1, 224, 224),
                binary_label=i % 2,
                method_label=i % 5,
                task_id=0,
            )
        assert len(buf) == 50

        batch = buf.sample_batch(batch_size=16)
        assert batch is not None
        assert batch["image"].shape[0] == 16
        assert batch["freq_map"].shape[0] == 16

    def test_reservoir_capacity(self):
        buf = ReservoirReplayBuffer(capacity=50)
        for i in range(200):
            buf.add(torch.randn(3, 224, 224), torch.randn(1, 224, 224), i % 2, i % 5, task_id=i // 50)
        assert len(buf) == 50  # never exceeds capacity

    def test_exclude_task(self):
        buf = ReservoirReplayBuffer(capacity=200)
        for i in range(50):
            buf.add(torch.randn(3, 224, 224), torch.randn(1, 224, 224), 0, 0, task_id=0)
        for i in range(50):
            buf.add(torch.randn(3, 224, 224), torch.randn(1, 224, 224), 1, 1, task_id=1)

        batch = buf.sample_batch(batch_size=20, exclude_task=1)
        if batch is not None:
            assert all(t == 0 for t in batch["task_id"].tolist())

    def test_stats(self):
        buf = ReservoirReplayBuffer(capacity=100)
        for i in range(60):
            buf.add(torch.randn(3, 224, 224), torch.randn(1, 224, 224), i % 2, i % 3, task_id=i // 30)
        stats = buf.stats()
        assert "total" in stats
        assert stats["total"] == 60
        assert stats["fill_ratio"] == 0.6
