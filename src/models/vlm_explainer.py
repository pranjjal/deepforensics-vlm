"""
VLM (Vision-Language Model) Explanation Module.

Uses LLaVA-1.5 to generate natural language forensic explanations
for deepfake detection decisions.

The system prompt guides the model to act as a forensic expert,
providing technical analysis of:
  - Which specific visual artifacts indicate manipulation
  - What generation method was likely used and why
  - Confidence caveats and uncertainty communication
"""

import torch
from PIL import Image
from typing import Dict, Optional, Union
import numpy as np


FORENSIC_SYSTEM_PROMPT = """You are a forensic media authentication expert with deep knowledge of deepfake generation methods and their detectable artifacts. You analyze face images and videos to determine their authenticity.

When analyzing an image, look for:
1. BLENDING ARTIFACTS: Unnatural edges, color mismatches, or texture discontinuities around the face boundary
2. TEMPORAL INCONSISTENCIES (videos): Unnatural blinking, lip synchronization errors, head pose jitter
3. FREQUENCY ARTIFACTS: GAN upsampling checkerboard patterns visible in frequency domain
4. SEMANTIC INCONSISTENCIES: Asymmetric features, unrealistic skin texture, lighting mismatches
5. DIFFUSION ARTIFACTS: Over-smooth textures, semantic hallucinations, prompt-specific patterns

Your analysis should be:
- Specific and technical (name the exact artifacts you observe)
- Calibrated (communicate uncertainty when confidence is low)
- Actionable (suggest what additional analysis might be needed)
"""


class VLMExplainer:
    """
    Wrapper around LLaVA-1.5 for forensic explanation generation.

    Loads the model in 4-bit quantization by default to fit on consumer GPUs.
    """

    def __init__(
        self,
        model_id: str = "llava-hf/llava-1.5-7b-hf",
        load_in_4bit: bool = True,
        device: Optional[str] = None,
    ):
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._processor = None
        self.load_in_4bit = load_in_4bit

    def _load(self):
        """Lazy-load the model on first use (saves VRAM when not needed)."""
        if self._model is not None:
            return

        print(f"[VLMExplainer] Loading {self.model_id}...")
        from transformers import LlavaForConditionalGeneration, AutoProcessor, BitsAndBytesConfig

        self._processor = AutoProcessor.from_pretrained(self.model_id)

        quantization_config = None
        if self.load_in_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )

        self._model = LlavaForConditionalGeneration.from_pretrained(
            self.model_id,
            torch_dtype=torch.float16,
            device_map="auto",
            quantization_config=quantization_config,
        )
        print("[VLMExplainer] Model loaded.")

    def generate_explanation(
        self,
        image: Union[Image.Image, np.ndarray, torch.Tensor],
        detection_result: Dict,
        max_new_tokens: int = 200,
        temperature: float = 0.3,
    ) -> str:
        """
        Generate a natural language forensic explanation for a detection result.

        Args:
            image: The face image (PIL, numpy, or tensor).
            detection_result: Dict with keys:
                - 'is_fake': bool
                - 'fake_confidence': float
                - 'predicted_method': str (human-readable method name)
            max_new_tokens: Maximum length of the generated explanation.
            temperature: Sampling temperature (lower = more factual).

        Returns:
            Natural language forensic explanation string.
        """
        self._load()

        # Normalize image to PIL
        pil_image = self._to_pil(image)

        verdict = "MANIPULATED/DEEPFAKE" if detection_result["is_fake"] else "AUTHENTIC/REAL"
        confidence = detection_result.get("fake_confidence", 0.5)
        method = detection_result.get("predicted_method", "Unknown")

        prompt = (
            f"USER: <image>\n"
            f"Detection System Output:\n"
            f"  Verdict: {verdict}\n"
            f"  Fake Probability: {confidence:.1%}\n"
            f"  Predicted Generation Method: {method}\n\n"
            f"{FORENSIC_SYSTEM_PROMPT}\n\n"
            f"Provide a forensic analysis explaining the visual evidence for this verdict. "
            f"Be specific about which artifacts in this particular image support the conclusion. "
            f"If the confidence is below 70%, state your uncertainty clearly.\n"
            f"ASSISTANT:"
        )

        inputs = self._processor(
            text=prompt,
            images=pil_image,
            return_tensors="pt"
        )
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}

        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                repetition_penalty=1.1,
            )

        # Decode only the new tokens (after the prompt)
        input_len = inputs["input_ids"].shape[1]
        explanation = self._processor.decode(
            output_ids[0][input_len:],
            skip_special_tokens=True
        ).strip()

        return explanation

    def generate_structured_report(
        self,
        image: Union[Image.Image, np.ndarray, torch.Tensor],
        detection_result: Dict,
    ) -> Dict[str, str]:
        """
        Generate a structured forensic report with sections.

        Returns dict with: verdict, confidence_assessment, artifacts_detected,
        method_evidence, recommendations.
        """
        self._load()
        pil_image = self._to_pil(image)

        verdict = "MANIPULATED" if detection_result["is_fake"] else "AUTHENTIC"
        confidence = detection_result.get("fake_confidence", 0.5)
        method = detection_result.get("predicted_method", "Unknown")

        prompt = (
            f"USER: <image>\n"
            f"Automated detection: {verdict} ({confidence:.1%} confidence), method: {method}\n\n"
            f"Provide a structured forensic report with these exact sections:\n"
            f"VERDICT: [one sentence conclusion]\n"
            f"CONFIDENCE: [assessment of detection reliability]\n"
            f"ARTIFACTS: [specific visual artifacts observed]\n"
            f"METHOD_EVIDENCE: [evidence linking to {method}]\n"
            f"RECOMMENDATIONS: [what additional analysis is suggested]\n"
            f"ASSISTANT:"
        )

        inputs = self._processor(text=prompt, images=pil_image, return_tensors="pt")
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}

        with torch.no_grad():
            output_ids = self._model.generate(**inputs, max_new_tokens=300, temperature=0.2, do_sample=False)

        input_len = inputs["input_ids"].shape[1]
        raw = self._processor.decode(output_ids[0][input_len:], skip_special_tokens=True)

        # Parse sections
        report = {}
        for section in ["VERDICT", "CONFIDENCE", "ARTIFACTS", "METHOD_EVIDENCE", "RECOMMENDATIONS"]:
            start = raw.find(f"{section}:")
            if start != -1:
                content_start = start + len(section) + 1
                next_section = len(raw)
                for other in ["VERDICT", "CONFIDENCE", "ARTIFACTS", "METHOD_EVIDENCE", "RECOMMENDATIONS"]:
                    pos = raw.find(f"{other}:", content_start)
                    if pos != -1 and pos < next_section:
                        next_section = pos
                report[section.lower()] = raw[content_start:next_section].strip()

        return report

    def unload(self):
        """Free GPU memory by unloading the model."""
        if self._model is not None:
            del self._model
            del self._processor
            self._model = None
            self._processor = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print("[VLMExplainer] Model unloaded.")

    @staticmethod
    def _to_pil(image) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        elif isinstance(image, np.ndarray):
            if image.dtype != np.uint8:
                image = (image * 255).clip(0, 255).astype(np.uint8)
            return Image.fromarray(image).convert("RGB")
        elif isinstance(image, torch.Tensor):
            img_np = image.detach().cpu()
            if img_np.shape[0] == 3:
                img_np = img_np.permute(1, 2, 0)
            img_np = ((img_np.numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
            return Image.fromarray(img_np).convert("RGB")
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")


# ---------------------------------------------------------------------------
# Lightweight mock explainer (for testing without GPU)
# ---------------------------------------------------------------------------

class MockVLMExplainer:
    """
    Deterministic mock that returns template-based explanations.
    Use this during development when LLaVA is not available.
    """

    TEMPLATES = {
        True: [
            "The image exhibits characteristic blending artifacts along the facial boundary, "
            "with subtle color discontinuities near the jaw and hairline. The frequency domain "
            "analysis reveals periodic GAN upsampling patterns consistent with {method} generation.",
            "Several forensic indicators suggest manipulation: unnatural skin texture smoothness, "
            "asymmetric eye reflections, and high-frequency checkerboard patterns in the DCT map. "
            "The predicted {method} method characteristically produces these specific artifacts.",
        ],
        False: [
            "No significant manipulation artifacts detected. The frequency spectrum shows natural "
            "noise distribution without GAN fingerprints. Facial boundaries, texture, and lighting "
            "appear consistent with authentic photography.",
            "The image passes forensic analysis. Natural high-frequency detail is preserved, "
            "blending boundaries are absent, and the DCT frequency map shows expected natural "
            "image statistics.",
        ],
    }

    def generate_explanation(self, image, detection_result: Dict, **kwargs) -> str:
        import random
        is_fake = detection_result.get("is_fake", False)
        method = detection_result.get("predicted_method", "unknown")
        templates = self.TEMPLATES[is_fake]
        return random.choice(templates).format(method=method)

    def generate_structured_report(self, image, detection_result: Dict) -> Dict[str, str]:
        is_fake = detection_result.get("is_fake", False)
        method = detection_result.get("predicted_method", "Unknown")
        confidence = detection_result.get("fake_confidence", 0.5)
        return {
            "verdict": f"Image is {'manipulated' if is_fake else 'authentic'} ({confidence:.1%} confidence)",
            "confidence": "High" if abs(confidence - 0.5) > 0.3 else "Moderate",
            "artifacts": "GAN upsampling patterns, blending artifacts" if is_fake else "None detected",
            "method_evidence": f"Consistent with {method} generation" if is_fake else "N/A",
            "recommendations": "Manual review recommended" if 0.4 < confidence < 0.6 else "Automated result reliable",
        }
