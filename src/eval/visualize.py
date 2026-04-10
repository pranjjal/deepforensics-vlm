"""
GradCAM and t-SNE visualization utilities for DeepForensics-VLM.

Provides:
  - GradCAM heatmaps overlaid on face images (shows where model focuses)
  - t-SNE of feature space (shows class separation per task)
  - Frequency artifact visualization
  - Training loss / accuracy curves
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import cv2
from PIL import Image
from typing import Dict, List, Optional, Tuple, Union
from sklearn.manifold import TSNE
import seaborn as sns


# ---------------------------------------------------------------------------
# GradCAM
# ---------------------------------------------------------------------------

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping.

    Highlights regions of the image most responsible for the deepfake verdict.
    This provides visual forensic evidence that aligns with the VLM explanation.
    """

    def __init__(self, model: nn.Module, target_layer_name: str = "encoder.freq_encoder.backbone.blocks[-1]"):
        self.model = model
        self.gradients: Optional[torch.Tensor] = None
        self.activations: Optional[torch.Tensor] = None
        self._hooks = []

        # Register hooks on target layer
        target_layer = self._get_layer(target_layer_name)
        if target_layer is not None:
            self._hooks.append(
                target_layer.register_forward_hook(self._save_activations)
            )
            self._hooks.append(
                target_layer.register_backward_hook(self._save_gradients)
            )

    def _get_layer(self, name: str) -> Optional[nn.Module]:
        try:
            parts = name.split(".")
            layer = self.model
            for part in parts:
                if "[" in part:
                    attr, idx = part.split("[")
                    idx = int(idx.rstrip("]"))
                    layer = getattr(layer, attr)[idx]
                else:
                    layer = getattr(layer, part)
            return layer
        except (AttributeError, IndexError):
            print(f"[GradCAM] Could not find layer: {name}. Falling back to freq_encoder backbone.")
            return None

    def _save_activations(self, module, input, output):
        self.activations = output.detach()

    def _save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(
        self,
        images: torch.Tensor,
        freq_maps: torch.Tensor,
        target_class: int = 1,
    ) -> np.ndarray:
        """
        Generate GradCAM heatmap.

        Args:
            images: (B, 3, H, W) — currently only B=1 is supported.
            freq_maps: (B, 1, H, W)
            target_class: 1 = fake (default), 0 = real.

        Returns:
            (H, W) heatmap array in [0, 1].
        """
        self.model.eval()
        images.requires_grad_(True)

        binary_logits, _ = self.model(images, freq_maps)
        score = binary_logits[0, target_class]

        self.model.zero_grad()
        score.backward()

        if self.gradients is None or self.activations is None:
            # Fallback: use gradient of input
            return self._gradient_saliency(images)

        # Global average pooling of gradients
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (B, C, 1, 1)
        cam = (weights * self.activations).sum(dim=1)             # (B, H', W')
        cam = torch.relu(cam)[0].cpu().numpy()                    # (H', W')

        # Normalize and resize to input size
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        h, w = images.shape[2], images.shape[3]
        cam = cv2.resize(cam, (w, h))

        return cam

    def _gradient_saliency(self, images: torch.Tensor) -> np.ndarray:
        grad = images.grad.abs().mean(dim=1)[0].cpu().numpy()
        grad = (grad - grad.min()) / (grad.max() - grad.min() + 1e-8)
        return grad

    def overlay_heatmap(
        self,
        image: Union[np.ndarray, torch.Tensor, Image.Image],
        heatmap: np.ndarray,
        alpha: float = 0.5,
        colormap: int = cv2.COLORMAP_JET,
    ) -> np.ndarray:
        """Overlay GradCAM heatmap on the original image."""
        # Convert image to uint8 numpy
        if isinstance(image, torch.Tensor):
            img = ((image.cpu().permute(1, 2, 0).numpy() + 1) * 127.5).astype(np.uint8)
        elif isinstance(image, Image.Image):
            img = np.array(image)
        else:
            img = image

        img = cv2.resize(img, (heatmap.shape[1], heatmap.shape[0]))

        heatmap_colored = cv2.applyColorMap(
            (heatmap * 255).astype(np.uint8), colormap
        )
        heatmap_rgb = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

        overlay = (img * (1 - alpha) + heatmap_rgb * alpha).astype(np.uint8)
        return overlay

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []


# ---------------------------------------------------------------------------
# t-SNE Feature Visualization
# ---------------------------------------------------------------------------

def plot_feature_tsne(
    features: np.ndarray,
    labels: np.ndarray,
    label_names: Optional[Dict[int, str]] = None,
    title: str = "Feature Space (t-SNE)",
    save_path: Optional[str] = None,
    perplexity: float = 30.0,
    n_iter: int = 1000,
) -> plt.Figure:
    """
    Run t-SNE on features and plot colored by class.

    Args:
        features: (N, D) feature matrix.
        labels: (N,) integer class labels.
        label_names: Optional {int: str} mapping.
    """
    tsne = TSNE(n_components=2, perplexity=perplexity, n_iter=n_iter, random_state=42)
    embeddings = tsne.fit_transform(features)

    unique_labels = np.unique(labels)
    colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels)))

    fig, ax = plt.subplots(figsize=(10, 8))

    for label, color in zip(unique_labels, colors):
        mask = labels == label
        name = (label_names or {}).get(int(label), str(label))
        ax.scatter(
            embeddings[mask, 0],
            embeddings[mask, 1],
            c=[color],
            label=name,
            alpha=0.6,
            s=20,
            edgecolors="none",
        )

    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=9)
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    ax.set_xticks([])
    ax.set_yticks([])

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


# ---------------------------------------------------------------------------
# Frequency artifact visualization
# ---------------------------------------------------------------------------

def visualize_frequency_artifacts(
    real_image: torch.Tensor,
    fake_image: torch.Tensor,
    fake_method: str = "Deepfake",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Side-by-side comparison of real vs fake frequency maps.
    Shows the characteristic GAN artifacts visible in FFT space.
    """
    def compute_fft(tensor: torch.Tensor) -> np.ndarray:
        img = ((tensor.permute(1, 2, 0).numpy() + 1) * 127.5).astype(np.uint8)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        fft = np.fft.fft2(gray)
        fft_shifted = np.fft.fftshift(fft)
        magnitude = np.log(np.abs(fft_shifted) + 1e-8)
        return magnitude

    real_fft = compute_fft(real_image)
    fake_fft = compute_fft(fake_image)
    diff = fake_fft - real_fft

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    def to_display(tensor):
        return ((tensor.permute(1, 2, 0).numpy() + 1) * 127.5).astype(np.uint8)

    axes[0, 0].imshow(to_display(real_image));  axes[0, 0].set_title("Real Image")
    axes[0, 1].imshow(real_fft, cmap="RdBu");   axes[0, 1].set_title("Real FFT Magnitude")
    axes[0, 2].axis("off")

    axes[1, 0].imshow(to_display(fake_image));  axes[1, 0].set_title(f"Fake: {fake_method}")
    axes[1, 1].imshow(fake_fft, cmap="RdBu");   axes[1, 1].set_title("Fake FFT Magnitude")
    axes[1, 2].imshow(diff, cmap="seismic");    axes[1, 2].set_title("FFT Difference\n(Fake − Real)")
    axes[1, 2].set_xlabel("Red = GAN artifact regions")

    for ax in axes.flat:
        ax.axis("off")

    plt.suptitle("Frequency Domain Forensic Analysis", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
