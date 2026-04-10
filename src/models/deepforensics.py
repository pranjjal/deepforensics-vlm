"""
Full DeepForensics-VLM model combining all components.

Provides:
  - Forward pass for training
  - Inference with explanation
  - Checkpoint save/load
  - Trainable parameter reporting
"""

import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Optional, Tuple, Union
from PIL import Image

from .dual_encoder import DeepForensicsEncoder
from .attribution_head import AttributionHead
from .vlm_explainer import VLMExplainer, MockVLMExplainer
from src.data.datasets import METHOD_NAMES, NUM_METHODS


class DeepForensicsVLM(nn.Module):
    """
    Full DeepForensics-VLM model.

    Usage:
        model = DeepForensicsVLM()
        # Training:
        binary_logits, method_logits = model(images, freq_maps)
        # Inference:
        result = model.predict(image, freq_map, explain=True)
    """

    def __init__(
        self,
        embed_dim: int = 768,
        num_methods: int = NUM_METHODS,
        clip_model: str = "ViT-L-14",
        clip_pretrained: str = "openai",
        use_lora: bool = True,
        lora_r: int = 16,
        use_vlm: bool = False,      # Set True when GPU available for LLaVA
        vlm_model_id: str = "llava-hf/llava-1.5-7b-hf",
        vlm_4bit: bool = True,
    ):
        super().__init__()

        # Core components
        self.encoder = DeepForensicsEncoder(
            embed_dim=embed_dim,
            clip_model=clip_model,
            clip_pretrained=clip_pretrained,
            use_lora=use_lora,
            lora_r=lora_r,
        )

        self.head = AttributionHead(
            embed_dim=embed_dim,
            num_methods=num_methods,
        )

        # VLM explainer (lazy-load due to memory)
        if use_vlm:
            self.explainer = VLMExplainer(vlm_model_id, load_in_4bit=vlm_4bit)
        else:
            self.explainer = MockVLMExplainer()

        self.embed_dim = embed_dim

    # ------------------------------------------------------------------
    # Training forward pass
    # ------------------------------------------------------------------

    def forward(
        self,
        images: torch.Tensor,
        freq_maps: torch.Tensor,
        return_features: bool = False,
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Args:
            images: (B, 3, H, W)
            freq_maps: (B, 1, H, W)
            return_features: If True, also return the intermediate features.

        Returns:
            binary_logits: (B, 2)
            method_logits: (B, num_methods)
            [features: (B, D)] — only if return_features=True
        """
        features = self.encoder(images, freq_maps)
        binary_logits, method_logits = self.head(features)

        if return_features:
            return binary_logits, method_logits, features
        return binary_logits, method_logits

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict(
        self,
        image: Union[torch.Tensor, Image.Image],
        freq_map: Optional[torch.Tensor] = None,
        explain: bool = True,
        structured: bool = False,
    ) -> Dict:
        """
        Full inference pipeline including explanation.

        Args:
            image: Single image as tensor (3, H, W) or PIL.
            freq_map: Optional pre-computed DCT map (1, H, W).
                      If None, computed automatically.
            explain: Whether to generate VLM explanation.
            structured: If explain=True, generate structured report.

        Returns:
            Dict with verdict, confidence, method, explanation.
        """
        self.eval()

        # Prepare tensors
        if isinstance(image, Image.Image):
            from torchvision import transforms
            t = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.5]*3, [0.5]*3),
            ])
            image_tensor = t(image)
        else:
            image_tensor = image

        if freq_map is None:
            from src.data.face_extractor import FaceExtractor
            fe = FaceExtractor()
            freq_map = fe.extract_frequency_map(image_tensor)

        # Forward pass
        img_batch = image_tensor.unsqueeze(0).to(next(self.parameters()).device)
        freq_batch = freq_map.unsqueeze(0).to(next(self.parameters()).device)

        binary_logits, method_logits, features = self.forward(img_batch, freq_batch, return_features=True)
        prediction = self.head.predict(features)

        is_fake = prediction["is_fake"][0].item()
        fake_prob = prediction["fake_confidence"][0].item()
        method_idx = prediction["predicted_method"][0].item()
        method_name = METHOD_NAMES.get(method_idx, f"Method_{method_idx}")

        result = {
            "verdict": "DEEPFAKE" if is_fake else "AUTHENTIC",
            "is_fake": is_fake,
            "fake_probability": fake_prob,
            "confidence": fake_prob if is_fake else 1 - fake_prob,
            "predicted_method": method_name,
            "method_index": method_idx,
            "features": features[0].cpu(),
        }

        # VLM explanation
        if explain:
            detection_info = {
                "is_fake": is_fake,
                "fake_confidence": fake_prob,
                "predicted_method": method_name,
            }
            if structured:
                result["report"] = self.explainer.generate_structured_report(image, detection_info)
            else:
                result["explanation"] = self.explainer.generate_explanation(image, detection_info)

        return result

    # ------------------------------------------------------------------
    # Parameter utilities
    # ------------------------------------------------------------------

    def count_parameters(self) -> Dict[str, int]:
        encoder_trainable = sum(p.numel() for p in self.encoder.parameters() if p.requires_grad)
        encoder_total = sum(p.numel() for p in self.encoder.parameters())
        head_total = sum(p.numel() for p in self.head.parameters())

        return {
            "encoder_trainable": encoder_trainable,
            "encoder_total": encoder_total,
            "head_total": head_total,
            "trainable_ratio": encoder_trainable / encoder_total if encoder_total > 0 else 0,
        }

    def print_parameter_summary(self):
        counts = self.count_parameters()
        print("\n" + "="*50)
        print("DeepForensics-VLM Parameter Summary")
        print("="*50)
        print(f"Encoder trainable:  {counts['encoder_trainable']:>12,}")
        print(f"Encoder total:      {counts['encoder_total']:>12,}")
        print(f"Head params:        {counts['head_total']:>12,}")
        print(f"Trainable ratio:    {counts['trainable_ratio']:>12.2%}")
        print("="*50 + "\n")

    # ------------------------------------------------------------------
    # Checkpoint management
    # ------------------------------------------------------------------

    def save_checkpoint(self, path: str, task_id: int, epoch: int, metrics: Dict):
        """Save task-aware checkpoint."""
        save_dict = {
            "task_id": task_id,
            "epoch": epoch,
            "metrics": metrics,
            "encoder_state": self.encoder.state_dict(),
            "head_state": self.head.state_dict(),
            "embed_dim": self.embed_dim,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(save_dict, path)
        print(f"[Checkpoint] Saved task {task_id} epoch {epoch} → {path}")

    def load_checkpoint(self, path: str) -> Dict:
        """Load task-aware checkpoint."""
        ckpt = torch.load(path, map_location="cpu")
        self.encoder.load_state_dict(ckpt["encoder_state"])
        self.head.load_state_dict(ckpt["head_state"])
        print(f"[Checkpoint] Loaded task {ckpt['task_id']} epoch {ckpt['epoch']} from {path}")
        return ckpt
