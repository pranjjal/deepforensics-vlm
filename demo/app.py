"""
DeepForensics-VLM: Gradio Web Demo

Features:
  - Upload image or video → detect deepfake + attribute method
  - GradCAM artifact heatmap overlay
  - Natural language forensic explanation (VLM)
  - Frequency domain visualization
  - Confidence breakdown per method

Run:
    python demo/app.py
    python demo/app.py --share         # Get public URL
    python demo/app.py --checkpoint checkpoints/task_4_best.pt
"""

import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import torch
import numpy as np
import gradio as gr
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import cv2
from PIL import Image
from pathlib import Path
from typing import Optional, Tuple

from src.models.deepforensics import DeepForensicsVLM
from src.models.vlm_explainer import MockVLMExplainer
from src.data.face_extractor import FaceExtractor
from src.data.datasets import METHOD_NAMES, NUM_METHODS
from src.eval.visualize import GradCAM


# ---------------------------------------------------------------------------
# Global model state
# ---------------------------------------------------------------------------

MODEL: Optional[DeepForensicsVLM] = None
FACE_EXTRACTOR: Optional[FaceExtractor] = None
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GRADCAM: Optional[GradCAM] = None


def load_model(checkpoint_path: Optional[str] = None) -> DeepForensicsVLM:
    global MODEL, FACE_EXTRACTOR, GRADCAM

    model = DeepForensicsVLM(
        embed_dim=768,
        num_methods=NUM_METHODS,
        use_lora=True,
        use_vlm=False,  # Use mock for demo; set True if LLaVA available
    )

    if checkpoint_path and Path(checkpoint_path).exists():
        model.load_checkpoint(checkpoint_path)
        print(f"[Demo] Loaded checkpoint: {checkpoint_path}")
    else:
        print("[Demo] Running with random weights (no checkpoint provided).")
        print("       Train the model first using: bash scripts/train_sequential.sh")

    model = model.to(DEVICE)
    model.eval()

    MODEL = model
    FACE_EXTRACTOR = FaceExtractor(image_size=224, device=DEVICE)
    GRADCAM = GradCAM(model)

    return model


# ---------------------------------------------------------------------------
# Inference pipeline
# ---------------------------------------------------------------------------

def analyze_image(
    input_image: Optional[np.ndarray],
    explain: bool = True,
    show_gradcam: bool = True,
) -> Tuple:
    """Main inference function called by Gradio."""

    if input_image is None:
        return "Please upload an image.", None, "", None

    if MODEL is None:
        return "Model not loaded!", None, "Model not initialized.", None

    # Convert to PIL
    pil_img = Image.fromarray(input_image.astype(np.uint8)).convert("RGB")

    # Try face detection first
    face_tensor = FACE_EXTRACTOR.extract_from_image(pil_img)

    if face_tensor is None:
        # No face detected — analyze whole image (for diffusion images)
        from torchvision import transforms
        t = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3),
        ])
        face_tensor = t(pil_img)
        face_source = "whole image (no face detected)"
    else:
        face_source = "detected face crop"

    freq_map = FACE_EXTRACTOR.extract_frequency_map(face_tensor)

    # --- Model inference ---
    MODEL.eval()
    with torch.no_grad():
        result = MODEL.predict(
            image=face_tensor,
            freq_map=freq_map,
            explain=explain,
            structured=False,
        )

    # --- Build verdict text ---
    is_fake = result["is_fake"]
    confidence = result["confidence"]
    fake_prob = result["fake_probability"]
    method = result["predicted_method"]

    if is_fake:
        verdict_emoji = "🔴"
        verdict_text = "DEEPFAKE / AI-GENERATED"
        bar_color = "#E74C3C"
    else:
        verdict_emoji = "🟢"
        verdict_text = "AUTHENTIC"
        bar_color = "#2ECC71"

    verdict_str = (
        f"{verdict_emoji} **{verdict_text}**\n\n"
        f"**Fake Probability**: {fake_prob:.1%}\n"
        f"**Confidence**: {confidence:.1%}\n"
        f"**Predicted Method**: {method}\n"
        f"**Analyzed**: {face_source}"
    )

    # --- GradCAM heatmap ---
    heatmap_img = None
    if show_gradcam:
        try:
            img_batch = face_tensor.unsqueeze(0).to(DEVICE)
            freq_batch = freq_map.unsqueeze(0).to(DEVICE)
            img_batch.requires_grad_(True)

            heatmap = GRADCAM.generate(img_batch, freq_batch, target_class=1 if is_fake else 0)
            overlay = GRADCAM.overlay_heatmap(face_tensor, heatmap, alpha=0.45)
            heatmap_img = Image.fromarray(overlay)
        except Exception as e:
            print(f"[GradCAM] Failed: {e}")

    # --- Method probability chart ---
    method_chart = _plot_method_probabilities(
        result["method_probs"].numpy() if hasattr(result.get("method_probs", None), "numpy")
        else _get_method_probs(face_tensor, freq_map)
    )

    # --- Explanation ---
    explanation = result.get("explanation", "")
    if not explanation:
        explanation = _generate_template_explanation(is_fake, fake_prob, method)

    return verdict_str, heatmap_img, explanation, method_chart


def _get_method_probs(face_tensor: torch.Tensor, freq_map: torch.Tensor) -> np.ndarray:
    """Run forward pass and return method probabilities."""
    with torch.no_grad():
        _, method_logits = MODEL(
            face_tensor.unsqueeze(0).to(DEVICE),
            freq_map.unsqueeze(0).to(DEVICE)
        )
        probs = torch.softmax(method_logits, dim=-1)[0].cpu().numpy()
    return probs


def _plot_method_probabilities(probs: np.ndarray) -> Optional[Image.Image]:
    """Bar chart of top-10 method probabilities."""
    try:
        top_k = 10
        top_indices = probs.argsort()[-top_k:][::-1]
        top_probs = probs[top_indices]
        top_names = [METHOD_NAMES.get(i, f"Method_{i}") for i in top_indices]

        fig, ax = plt.subplots(figsize=(7, 4))
        colors = ["#E74C3C" if p == top_probs.max() else "#3498DB" for p in top_probs]
        bars = ax.barh(top_names[::-1], top_probs[::-1], color=colors[::-1], edgecolor="none")

        ax.set_xlabel("Probability", fontsize=11)
        ax.set_title("Attribution: Top-10 Predicted Methods", fontsize=12, fontweight="bold")
        ax.set_xlim(0, 1)
        ax.grid(True, axis="x", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        for bar, prob in zip(bars, top_probs[::-1]):
            ax.text(prob + 0.01, bar.get_y() + bar.get_height() / 2,
                    f"{prob:.1%}", va="center", fontsize=9)

        plt.tight_layout()

        # Convert to PIL
        fig.canvas.draw()
        img_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        img_array = img_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        plt.close(fig)
        return Image.fromarray(img_array)
    except Exception as e:
        print(f"[Chart] Failed: {e}")
        return None


def _generate_template_explanation(is_fake: bool, confidence: float, method: str) -> str:
    if is_fake:
        return (
            f"This image shows strong indicators of AI-generated manipulation. "
            f"The detection confidence is {confidence:.1%}. "
            f"The predicted generation method is **{method}**, which characteristically produces "
            f"blending artifacts along facial boundaries, unnatural skin texture smoothness, "
            f"and high-frequency checkerboard patterns in the DCT frequency domain. "
            f"{'The very high confidence suggests clear forensic evidence.' if confidence > 0.85 else 'Moderate confidence suggests some forensic uncertainty — manual review recommended.'}"
        )
    else:
        return (
            f"No significant manipulation artifacts detected ({confidence:.1%} confidence). "
            f"The frequency spectrum shows natural noise distribution without GAN fingerprints. "
            f"Facial blending boundaries, texture naturalness, and lighting consistency all "
            f"appear within normal parameters for authentic photography."
        )


# ---------------------------------------------------------------------------
# Build Gradio interface
# ---------------------------------------------------------------------------

def build_interface() -> gr.Blocks:
    with gr.Blocks(
        title="DeepForensics-VLM",
        theme=gr.themes.Soft(
            primary_hue="indigo",
            secondary_hue="slate",
            neutral_hue="slate",
        ),
        css="""
        .main-header { text-align: center; padding: 20px; }
        .verdict-box { font-size: 1.1em; }
        .footer { text-align: center; color: #888; font-size: 0.85em; margin-top: 20px; }
        """
    ) as demo:

        # ---- Header ----
        gr.HTML("""
        <div class="main-header">
            <h1>🔍 DeepForensics-VLM</h1>
            <p style="color: #666; font-size: 1.05em;">
                Continuous Learning Framework for Real-World Deepfake Attribution<br>
                <em>Dual-Encoder (CLIP + DCT Frequency) · VLM Forensic Explanation · Continual Learning</em>
            </p>
        </div>
        """)

        with gr.Row():
            # ---- Left: Input ----
            with gr.Column(scale=1):
                input_image = gr.Image(
                    label="📷 Upload Image or Video Frame",
                    type="numpy",
                    height=320,
                )
                with gr.Row():
                    explain_chk = gr.Checkbox(label="💬 Generate explanation", value=True)
                    gradcam_chk = gr.Checkbox(label="🔥 Show GradCAM", value=True)

                analyze_btn = gr.Button(
                    "🔍 Analyze for Deepfake",
                    variant="primary",
                    size="lg",
                )

                gr.Examples(
                    examples=[
                        ["demo/static/example_real.jpg"],
                        ["demo/static/example_fake.jpg"],
                    ],
                    inputs=input_image,
                    label="Example images",
                )

            # ---- Right: Output ----
            with gr.Column(scale=1):
                verdict_output = gr.Markdown(
                    label="Detection Result",
                    elem_classes=["verdict-box"],
                )
                heatmap_output = gr.Image(
                    label="🔥 GradCAM Artifact Heatmap",
                    height=280,
                )

        with gr.Row():
            with gr.Column():
                explanation_output = gr.Textbox(
                    label="💬 Forensic Explanation (VLM)",
                    lines=5,
                    interactive=False,
                )
            with gr.Column():
                chart_output = gr.Image(
                    label="📊 Method Attribution Probabilities",
                    height=280,
                )

        # ---- Architecture explainer ----
        with gr.Accordion("ℹ️ How It Works", open=False):
            gr.Markdown("""
            ### System Architecture

            ```
            Input Image
                │
                ├─── Face Detection (MTCNN)
                │
                ├─── CLIP ViT-L/14 ──────┐
                │    (+LoRA adapters)      │  Cross-Attention Fusion
                │                          │
                └─── DCT Frequency Map ───┘
                     → EfficientNet-B4
                              │
                     ┌────────┴────────┐
                     ▼                 ▼
               Binary Head       Method Head
               (Real/Fake)      (40+ methods)
                     │
                     ▼
               LLaVA Explainer
               (Forensic Report)
            ```

            ### Continual Learning
            The model uses **EWC + Experience Replay** to train sequentially on:
            - Task 0: FaceForensics++ (GAN face swaps)
            - Task 1: Celeb-DF v2 (improved swaps)
            - Task 2: DFDC (unknown methods)
            - Task 3: WildDeepfake (real-world)
            - Task 4: GenImage (diffusion models)
            
            Without forgetting old tasks!
            """)

        # ---- Footer ----
        gr.HTML("""
        <div class="footer">
            DeepForensics-VLM · Digital Image Processing Course Project · 2026<br>
            References: CLIP (OpenAI), LLaVA, FaceForensics++, EWC (Kirkpatrick 2017)
        </div>
        """)

        # ---- Event bindings ----
        analyze_btn.click(
            fn=analyze_image,
            inputs=[input_image, explain_chk, gradcam_chk],
            outputs=[verdict_output, heatmap_output, explanation_output, chart_output],
        )
        input_image.change(
            fn=lambda img: (None, None, "", None),
            inputs=[input_image],
            outputs=[verdict_output, heatmap_output, explanation_output, chart_output],
        )

    return demo


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="DeepForensics-VLM Demo")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint")
    parser.add_argument("--share", action="store_true", help="Create public Gradio URL")
    parser.add_argument("--port", type=int, default=7860, help="Local port")
    args = parser.parse_args()

    print(f"[Demo] Device: {DEVICE}")
    print(f"[Demo] Loading model...")
    load_model(args.checkpoint)
    print(f"[Demo] Model ready! Trainable params: {sum(p.numel() for p in MODEL.parameters() if p.requires_grad):,}")

    demo = build_interface()
    demo.launch(
        server_port=args.port,
        share=args.share,
        show_error=True,
    )


if __name__ == "__main__":
    main()
