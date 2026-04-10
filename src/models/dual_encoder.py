"""
Dual-Encoder Backbone for DeepForensics-VLM.

Architecture:
  1. CLIP ViT-L/14 visual encoder (frozen) with LoRA adapters (trainable)
  2. Frequency encoder: EfficientNet-B4 operating on DCT maps
  3. Cross-attention fusion: spatial features attend to frequency features
  4. Final projection to shared embed_dim

This design leverages CLIP's strong generalization while adding
frequency-domain sensitivity not present in standard CLIP.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional

try:
    import open_clip
    OPENCLIP_AVAILABLE = True
except ImportError:
    OPENCLIP_AVAILABLE = False
    print("WARNING: open_clip not installed. Install with: pip install open-clip-torch")

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False
    print("WARNING: timm not installed. Install with: pip install timm")

try:
    from peft import get_peft_model, LoraConfig
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False
    print("WARNING: peft not installed. Install with: pip install peft")


# ---------------------------------------------------------------------------
# Frequency Encoder Branch
# ---------------------------------------------------------------------------

class FrequencyEncoder(nn.Module):
    """
    Processes DCT/FFT frequency maps to capture GAN/diffusion fingerprints.

    GANs leave characteristic periodic patterns in frequency space due to
    upsampling operations. This branch is specifically designed to detect them.
    """

    def __init__(self, in_channels: int = 1, embed_dim: int = 768):
        super().__init__()

        if not TIMM_AVAILABLE:
            raise ImportError("timm is required. pip install timm")

        self.backbone = timm.create_model(
            "efficientnet_b4",
            pretrained=True,
            in_chans=in_channels,
            num_classes=0,   # Remove classifier head
            global_pool="avg",
        )

        self.proj = nn.Sequential(
            nn.Linear(self.backbone.num_features, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

    def forward(self, freq_maps: torch.Tensor) -> torch.Tensor:
        """
        Args:
            freq_maps: (B, 1, H, W) DCT frequency maps.
        Returns:
            (B, embed_dim) feature vectors.
        """
        features = self.backbone(freq_maps)
        return self.proj(features)


# ---------------------------------------------------------------------------
# CLIP Visual Branch (with LoRA)
# ---------------------------------------------------------------------------

class CLIPVisualEncoder(nn.Module):
    """
    Wraps CLIP ViT-L/14 visual encoder with optional LoRA fine-tuning.

    By default, all CLIP weights are frozen. Only LoRA adapters are trained,
    keeping the trainable parameter count low (~2% of total).
    """

    def __init__(
        self,
        model_name: str = "ViT-L-14",
        pretrained: str = "openai",
        embed_dim: int = 768,
        use_lora: bool = True,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
    ):
        super().__init__()

        if not OPENCLIP_AVAILABLE:
            raise ImportError("open_clip is required. pip install open-clip-torch")

        # Load CLIP model
        clip_model, _, _ = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.visual = clip_model.visual

        # Freeze all CLIP parameters
        for param in self.visual.parameters():
            param.requires_grad = False

        # Apply LoRA adapters if requested
        if use_lora and PEFT_AVAILABLE:
            lora_config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                # Target query and value projections in attention layers
                target_modules=["q_proj", "v_proj", "out_proj", "c_fc"],
                lora_dropout=lora_dropout,
                bias="none",
            )
            self.visual = get_peft_model(self.visual, lora_config)
            self.visual.print_trainable_parameters()

        # Get CLIP output dimension
        clip_out_dim = clip_model.visual.output_dim
        self.proj = nn.Linear(clip_out_dim, embed_dim) if clip_out_dim != embed_dim else nn.Identity()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: (B, 3, H, W) normalized images.
        Returns:
            (B, embed_dim) visual features.
        """
        features = self.visual(images)
        return self.proj(features)


# ---------------------------------------------------------------------------
# Cross-Attention Fusion Module
# ---------------------------------------------------------------------------

class CrossAttentionFusion(nn.Module):
    """
    Fuses spatial CLIP features with frequency features using cross-attention.

    The spatial features (query) attend to frequency features (key/value),
    allowing the model to decide which frequency artifacts are spatially relevant.
    """

    def __init__(self, embed_dim: int = 768, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout),
        )

        self.fuse = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

    def forward(
        self,
        spatial_features: torch.Tensor,  # (B, D)
        freq_features: torch.Tensor,     # (B, D)
    ) -> torch.Tensor:
        # Reshape to sequence format for attention: (B, 1, D)
        q = spatial_features.unsqueeze(1)
        kv = freq_features.unsqueeze(1)

        # Cross-attention: spatial queries attend to frequency key/values
        attended, _ = self.cross_attn(q, kv, kv)
        attended = self.norm1(attended + q)  # Residual

        # FFN
        attended = self.norm2(attended + self.ffn(attended))
        attended = attended.squeeze(1)  # (B, D)

        # Concatenate and fuse
        fused = self.fuse(torch.cat([attended, freq_features], dim=-1))
        return fused


# ---------------------------------------------------------------------------
# Main Dual-Encoder
# ---------------------------------------------------------------------------

class DeepForensicsEncoder(nn.Module):
    """
    Main dual-encoder combining CLIP visual + frequency processing with fusion.

    This is the feature extraction backbone used across all tasks in the
    continual learning framework.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        clip_model: str = "ViT-L-14",
        clip_pretrained: str = "openai",
        use_lora: bool = True,
        lora_r: int = 16,
        freq_in_channels: int = 1,
    ):
        super().__init__()

        # Branch 1: CLIP visual features
        self.clip_encoder = CLIPVisualEncoder(
            model_name=clip_model,
            pretrained=clip_pretrained,
            embed_dim=embed_dim,
            use_lora=use_lora,
            lora_r=lora_r,
        )

        # Branch 2: Frequency artifact features
        self.freq_encoder = FrequencyEncoder(
            in_channels=freq_in_channels,
            embed_dim=embed_dim,
        )

        # Fusion
        self.fusion = CrossAttentionFusion(embed_dim=embed_dim)

        self.embed_dim = embed_dim

    def forward(
        self,
        images: torch.Tensor,
        freq_maps: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            images: (B, 3, H, W) face crops, normalized to [-1, 1].
            freq_maps: (B, 1, H, W) DCT frequency maps.
        Returns:
            (B, embed_dim) fused forensic features.
        """
        spatial_feats = self.clip_encoder(images)      # (B, D)
        freq_feats = self.freq_encoder(freq_maps)       # (B, D)
        fused = self.fusion(spatial_feats, freq_feats)  # (B, D)
        return fused

    def get_trainable_params(self):
        """Returns only trainable (LoRA + freq encoder + fusion) parameters."""
        return [p for p in self.parameters() if p.requires_grad]

    def count_parameters(self) -> Tuple[int, int]:
        """Returns (trainable, total) parameter counts."""
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return trainable, total
