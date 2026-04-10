"""
Face detection and extraction utilities.
Supports MTCNN (fast) and RetinaFace (accurate) backends.
"""

import cv2
import torch
import numpy as np
from pathlib import Path
from PIL import Image
from facenet_pytorch import MTCNN
from typing import List, Optional, Tuple, Union


class FaceExtractor:
    """
    Extracts face crops from images or video files.
    Also computes DCT frequency maps for artifact analysis.
    """

    def __init__(
        self,
        image_size: int = 224,
        margin: float = 0.3,
        device: Optional[str] = None,
        backend: str = "mtcnn",
    ):
        self.image_size = image_size
        self.margin = margin
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.backend = backend

        if backend == "mtcnn":
            self.detector = MTCNN(
                image_size=image_size,
                margin=int(image_size * margin),
                keep_all=False,
                post_process=True,
                device=self.device,
                select_largest=True,
            )
        else:
            raise ValueError(f"Unknown backend: {backend}. Use 'mtcnn'.")

    # ------------------------------------------------------------------
    # Image-level extraction
    # ------------------------------------------------------------------

    def extract_from_image(
        self, image: Union[str, Path, np.ndarray, Image.Image]
    ) -> Optional[torch.Tensor]:
        """
        Extract a single face crop from an image.

        Returns:
            Tensor of shape (3, H, W) in range [-1, 1], or None if no face found.
        """
        img_pil = self._to_pil(image)
        face = self.detector(img_pil)
        return face  # (3, H, W) float tensor or None

    def extract_batch(
        self, images: List[Union[str, Path, np.ndarray, Image.Image]]
    ) -> List[Optional[torch.Tensor]]:
        """Extract faces from a list of images."""
        pil_images = [self._to_pil(img) for img in images]
        faces = self.detector(pil_images)  # List[Tensor | None]
        return faces

    # ------------------------------------------------------------------
    # Video-level extraction
    # ------------------------------------------------------------------

    def extract_from_video(
        self,
        video_path: Union[str, Path],
        max_frames: int = 32,
        fps_sample: float = 1.0,
    ) -> List[torch.Tensor]:
        """
        Extract face crops from a video by sampling frames.

        Args:
            video_path: Path to video file.
            max_frames: Maximum number of face crops to return.
            fps_sample: How many frames per second to sample.

        Returns:
            List of (3, H, W) face tensors.
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {video_path}")

        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_interval = max(1, int(src_fps / fps_sample))

        faces = []
        frame_idx = 0

        while cap.isOpened() and len(faces) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_interval == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(frame_rgb)
                face = self.detector(pil_img)
                if face is not None:
                    faces.append(face)

            frame_idx += 1

        cap.release()
        return faces

    # ------------------------------------------------------------------
    # Frequency-domain analysis
    # ------------------------------------------------------------------

    def extract_frequency_map(
        self, face_tensor: torch.Tensor, log_scale: bool = True
    ) -> torch.Tensor:
        """
        Compute a DCT-based frequency artifact map from a face crop.

        GAN/diffusion models leave characteristic high-frequency fingerprints
        that are invisible to the naked eye but detectable in frequency space.

        Args:
            face_tensor: (3, H, W) float tensor, values in [-1, 1].

        Returns:
            (1, H, W) float tensor — normalized DCT magnitude map.
        """
        # Denormalize to [0, 255]
        img_np = ((face_tensor.permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).astype(
            np.uint8
        )

        # Convert to grayscale
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY).astype(np.float32)

        # Apply DCT
        dct = cv2.dct(gray)

        if log_scale:
            dct = np.log(np.abs(dct) + 1e-8)

        # Normalize to [0, 1]
        dct_min, dct_max = dct.min(), dct.max()
        if dct_max > dct_min:
            dct = (dct - dct_min) / (dct_max - dct_min)
        else:
            dct = np.zeros_like(dct)

        return torch.tensor(dct, dtype=torch.float32).unsqueeze(0)  # (1, H, W)

    def extract_fft_map(self, face_tensor: torch.Tensor) -> torch.Tensor:
        """
        Alternative: FFT-based frequency map (captures more global patterns).

        Returns:
            (1, H, W) log-magnitude FFT map.
        """
        img_np = ((face_tensor.permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).astype(
            np.uint8
        )
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY).astype(np.float32)

        fft = np.fft.fft2(gray)
        fft_shifted = np.fft.fftshift(fft)
        magnitude = np.log(np.abs(fft_shifted) + 1e-8)

        magnitude = (magnitude - magnitude.min()) / (magnitude.max() - magnitude.min() + 1e-8)
        return torch.tensor(magnitude, dtype=torch.float32).unsqueeze(0)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _to_pil(image: Union[str, Path, np.ndarray, Image.Image]) -> Image.Image:
        if isinstance(image, (str, Path)):
            return Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            if image.dtype != np.uint8:
                image = (image * 255).astype(np.uint8)
            return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image.ndim == 3 else image)
        elif isinstance(image, Image.Image):
            return image.convert("RGB")
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")
