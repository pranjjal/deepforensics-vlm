"""
Dataset classes for all deepfake detection benchmarks.

Datasets supported:
  - FaceForensics++ (FF++)
  - Celeb-DF v2
  - DFDC (DeepFake Detection Challenge)
  - WildDeepfake
  - GenImage (diffusion-generated)
  - UnifiedDeepfakeDataset (wraps all above for continual learning)
"""

import json
import random
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset, ConcatDataset

from .face_extractor import FaceExtractor


# ---------------------------------------------------------------------------
# Global method registry (used for attribution labels)
# ---------------------------------------------------------------------------

METHOD_REGISTRY: Dict[str, int] = {
    # Real
    "real": 0,
    # FaceForensics++ methods
    "Deepfakes": 1,
    "Face2Face": 2,
    "FaceSwap": 3,
    "NeuralTextures": 4,
    "FaceShifter": 5,
    # Celeb-DF
    "CelebDF": 6,
    # DFDC
    "DFDC": 7,
    # WildDeepfake
    "WildDeepfake": 8,
    # Diffusion models (GenImage)
    "StableDiffusion": 9,
    "DALL-E": 10,
    "Midjourney": 11,
    "IF": 12,
    "GLIDE": 13,
    "Wukong": 14,
    "ADM": 15,
    "VQDM": 16,
}

NUM_METHODS = len(METHOD_REGISTRY)
METHOD_NAMES = {v: k for k, v in METHOD_REGISTRY.items()}


# ---------------------------------------------------------------------------
# FaceForensics++
# ---------------------------------------------------------------------------

class FF_PlusPlus(Dataset):
    """
    FaceForensics++ dataset.

    Expects the standard directory structure after running the official
    download script:
        <root>/original_sequences/youtube/<compression>/frames/
        <root>/manipulated_sequences/<method>/<compression>/frames/

    Args:
        root: Root directory of the FaceForensics++ dataset.
        split: "train" | "val" | "test"
        compression: "raw" | "c23" | "c40"
        methods: Which manipulation methods to include (None = all).
        transform: Torchvision/albumentations transforms for the RGB face.
        freq_transform: Transform for the DCT frequency map.
        max_per_video: Max frames to sample per video (for class balance).
    """

    METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "FaceShifter"]

    def __init__(
        self,
        root: str,
        split: str = "train",
        compression: str = "c23",
        methods: Optional[List[str]] = None,
        transform: Optional[Callable] = None,
        freq_transform: Optional[Callable] = None,
        max_per_video: int = 50,
    ):
        self.root = Path(root)
        self.split = split
        self.compression = compression
        self.methods = methods or self.METHODS
        self.transform = transform
        self.freq_transform = freq_transform
        self.max_per_video = max_per_video

        self.face_extractor = FaceExtractor()
        self.samples = self._load_samples()

    def _load_samples(self) -> List[Dict]:
        # Load official split
        split_file = self.root / "splits" / f"{self.split}.json"
        if not split_file.exists():
            raise FileNotFoundError(
                f"Split file not found: {split_file}. "
                "Download from https://github.com/ondyari/FaceForensics"
            )

        with open(split_file) as f:
            pairs = json.load(f)  # List of [src_id, tgt_id]

        video_ids = set()
        for pair in pairs:
            video_ids.add(pair[0])
            video_ids.add(pair[1])

        samples = []

        # ---- Real frames ----
        real_base = self.root / "original_sequences" / "youtube" / self.compression / "frames"
        for vid_id in video_ids:
            folder = real_base / vid_id
            if not folder.exists():
                continue
            frames = sorted(folder.glob("*.png"))[: self.max_per_video]
            for frame in frames:
                samples.append({"path": str(frame), "binary_label": 0, "method_label": METHOD_REGISTRY["real"], "method": "real"})

        # ---- Fake frames ----
        for method in self.methods:
            fake_base = self.root / "manipulated_sequences" / method / self.compression / "frames"
            for pair in pairs:
                folder = fake_base / f"{pair[0]}_{pair[1]}"
                if not folder.exists():
                    continue
                frames = sorted(folder.glob("*.png"))[: self.max_per_video]
                for frame in frames:
                    samples.append({
                        "path": str(frame),
                        "binary_label": 1,
                        "method_label": METHOD_REGISTRY[method],
                        "method": method,
                    })

        random.shuffle(samples)
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]
        image = Image.open(sample["path"]).convert("RGB")

        if self.transform:
            image = self.transform(image)
        else:
            from torchvision import transforms
            image = transforms.ToTensor()(image)

        freq_map = self.face_extractor.extract_frequency_map(
            image if image.shape[0] == 3 else image.unsqueeze(0).squeeze(0)
        )

        if self.freq_transform:
            freq_map = self.freq_transform(freq_map)

        return {
            "image": image,
            "freq_map": freq_map,
            "binary_label": torch.tensor(sample["binary_label"], dtype=torch.long),
            "method_label": torch.tensor(sample["method_label"], dtype=torch.long),
            "method": sample["method"],
            "path": sample["path"],
        }


# ---------------------------------------------------------------------------
# Celeb-DF v2
# ---------------------------------------------------------------------------

class CelebDF(Dataset):
    """
    Celeb-DF v2 dataset.

    Structure expected:
        <root>/Celeb-real/frames/
        <root>/Celeb-synthesis/frames/
        <root>/YouTube-real/frames/
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        train_ratio: float = 0.8,
    ):
        self.root = Path(root)
        self.transform = transform
        self.face_extractor = FaceExtractor()

        all_samples = self._load_all()
        n_train = int(len(all_samples) * train_ratio)
        if split == "train":
            self.samples = all_samples[:n_train]
        else:
            self.samples = all_samples[n_train:]

    def _load_all(self) -> List[Dict]:
        samples = []

        # Real
        for real_dir in ["Celeb-real", "YouTube-real"]:
            d = self.root / real_dir / "frames"
            if d.exists():
                for img_path in d.rglob("*.png"):
                    samples.append({"path": str(img_path), "binary_label": 0, "method_label": METHOD_REGISTRY["real"], "method": "real"})

        # Fake
        fake_dir = self.root / "Celeb-synthesis" / "frames"
        if fake_dir.exists():
            for img_path in fake_dir.rglob("*.png"):
                samples.append({"path": str(img_path), "binary_label": 1, "method_label": METHOD_REGISTRY["CelebDF"], "method": "CelebDF"})

        random.shuffle(samples)
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = Image.open(sample["path"]).convert("RGB")

        if self.transform:
            image = self.transform(image)
        else:
            from torchvision import transforms
            image = transforms.ToTensor()(image)

        freq_map = self.face_extractor.extract_frequency_map(image)

        return {
            "image": image,
            "freq_map": freq_map,
            "binary_label": torch.tensor(sample["binary_label"], dtype=torch.long),
            "method_label": torch.tensor(sample["method_label"], dtype=torch.long),
            "method": sample["method"],
            "path": sample["path"],
        }


# ---------------------------------------------------------------------------
# DFDC (DeepFake Detection Challenge)
# ---------------------------------------------------------------------------

class DFDC(Dataset):
    """
    Facebook DeepFake Detection Challenge dataset.

    Structure:
        <root>/train/dfdc_train_part_X/
        <root>/train/metadata.json  (per-part metadata files)

    Download: https://www.kaggle.com/c/deepfake-detection-challenge/data
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        max_per_video: int = 20,
        preextracted_frames_dir: Optional[str] = None,
    ):
        self.root = Path(root)
        self.transform = transform
        self.max_per_video = max_per_video
        self.face_extractor = FaceExtractor()

        # If frames already extracted, load from there
        self.frames_dir = Path(preextracted_frames_dir) if preextracted_frames_dir else None
        self.samples = self._load_samples(split)

    def _load_samples(self, split: str) -> List[Dict]:
        samples = []
        parts_dir = self.root / "train"

        for meta_file in sorted(parts_dir.glob("*/metadata.json")):
            part_dir = meta_file.parent
            with open(meta_file) as f:
                metadata = json.load(f)

            for video_name, info in metadata.items():
                label = 0 if info["label"] == "REAL" else 1

                if self.frames_dir:
                    video_frames_dir = self.frames_dir / part_dir.name / video_name.replace(".mp4", "")
                    if video_frames_dir.exists():
                        frames = sorted(video_frames_dir.glob("*.jpg"))[: self.max_per_video]
                        for frame in frames:
                            samples.append({
                                "path": str(frame),
                                "binary_label": label,
                                "method_label": METHOD_REGISTRY["DFDC"] if label else METHOD_REGISTRY["real"],
                                "method": "DFDC" if label else "real",
                            })
                else:
                    video_path = part_dir / video_name
                    if video_path.exists():
                        samples.append({
                            "video_path": str(video_path),
                            "binary_label": label,
                            "method_label": METHOD_REGISTRY["DFDC"] if label else METHOD_REGISTRY["real"],
                            "method": "DFDC" if label else "real",
                        })

        random.shuffle(samples)

        # 80/20 split
        n = len(samples)
        train_end = int(0.8 * n)
        return samples[:train_end] if split == "train" else samples[train_end:]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        if "path" in sample:
            image = Image.open(sample["path"]).convert("RGB")
        else:
            # Extract single frame from video on-the-fly
            faces = self.face_extractor.extract_from_video(sample["video_path"], max_frames=1)
            if faces:
                image_tensor = faces[0]
                freq_map = self.face_extractor.extract_frequency_map(image_tensor)
                return {
                    "image": image_tensor,
                    "freq_map": freq_map,
                    "binary_label": torch.tensor(sample["binary_label"], dtype=torch.long),
                    "method_label": torch.tensor(sample["method_label"], dtype=torch.long),
                    "method": sample["method"],
                    "path": sample.get("video_path", ""),
                }
            image = Image.new("RGB", (224, 224))

        if self.transform:
            image = self.transform(image)
        else:
            from torchvision import transforms
            image = transforms.ToTensor()(image)

        freq_map = self.face_extractor.extract_frequency_map(image)

        return {
            "image": image,
            "freq_map": freq_map,
            "binary_label": torch.tensor(sample["binary_label"], dtype=torch.long),
            "method_label": torch.tensor(sample["method_label"], dtype=torch.long),
            "method": sample["method"],
            "path": sample.get("path", ""),
        }


# ---------------------------------------------------------------------------
# WildDeepfake
# ---------------------------------------------------------------------------

class WildDeepfake(Dataset):
    """
    WildDeepfake: collected from real-world internet videos.

    Structure:
        <root>/real_train/
        <root>/fake_train/
        <root>/real_test/
        <root>/fake_test/

    Download: https://github.com/deepfakeinthewild/deepfake-in-the-wild
    """

    def __init__(self, root: str, split: str = "train", transform: Optional[Callable] = None):
        self.root = Path(root)
        self.transform = transform
        self.face_extractor = FaceExtractor()
        self.samples = self._load_samples(split)

    def _load_samples(self, split: str) -> List[Dict]:
        suffix = "train" if split == "train" else "test"
        samples = []

        for img_path in (self.root / f"real_{suffix}").rglob("*.jpg"):
            samples.append({"path": str(img_path), "binary_label": 0, "method_label": METHOD_REGISTRY["real"], "method": "real"})

        for img_path in (self.root / f"fake_{suffix}").rglob("*.jpg"):
            samples.append({"path": str(img_path), "binary_label": 1, "method_label": METHOD_REGISTRY["WildDeepfake"], "method": "WildDeepfake"})

        random.shuffle(samples)
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = Image.open(sample["path"]).convert("RGB")

        if self.transform:
            image = self.transform(image)
        else:
            from torchvision import transforms
            image = transforms.ToTensor()(image)

        freq_map = self.face_extractor.extract_frequency_map(image)

        return {
            "image": image,
            "freq_map": freq_map,
            "binary_label": torch.tensor(sample["binary_label"], dtype=torch.long),
            "method_label": torch.tensor(sample["method_label"], dtype=torch.long),
            "method": sample["method"],
            "path": sample["path"],
        }


# ---------------------------------------------------------------------------
# GenImage (Diffusion-generated images)
# ---------------------------------------------------------------------------

class GenImage(Dataset):
    """
    GenImage: 1.35M AI-generated images from 8 diffusion models.

    Structure:
        <root>/<model_name>/train/ai/
        <root>/<model_name>/train/nature/   (real)

    Download: https://github.com/GenImage-Dataset/GenImage
    Models: SD1.4, SD1.5, SDXL, IF, Midjourney, VQDM, Wukong, ADM
    """

    MODEL_LABEL_MAP = {
        "stable_diffusion_v_1_4": METHOD_REGISTRY["StableDiffusion"],
        "stable_diffusion_v_1_5": METHOD_REGISTRY["StableDiffusion"],
        "midjourney": METHOD_REGISTRY["Midjourney"],
        "IF": METHOD_REGISTRY["IF"],
        "VQDM": METHOD_REGISTRY["VQDM"],
        "wukong": METHOD_REGISTRY["Wukong"],
        "ADM": METHOD_REGISTRY["ADM"],
        "GLIDE": METHOD_REGISTRY["GLIDE"],
    }

    def __init__(
        self,
        root: str,
        split: str = "train",
        models: Optional[List[str]] = None,
        transform: Optional[Callable] = None,
        max_per_model: int = 5000,
    ):
        self.root = Path(root)
        self.split = split
        self.models = models or list(self.MODEL_LABEL_MAP.keys())
        self.transform = transform
        self.max_per_model = max_per_model
        self.face_extractor = FaceExtractor()
        self.samples = self._load_samples()

    def _load_samples(self) -> List[Dict]:
        samples = []

        for model_name in self.models:
            model_dir = self.root / model_name / self.split
            if not model_dir.exists():
                continue

            method_label = self.MODEL_LABEL_MAP.get(model_name, METHOD_REGISTRY["StableDiffusion"])

            # Real images
            nature_dir = model_dir / "nature"
            if nature_dir.exists():
                imgs = list(nature_dir.rglob("*.jpg"))[: self.max_per_model]
                for img in imgs:
                    samples.append({"path": str(img), "binary_label": 0, "method_label": METHOD_REGISTRY["real"], "method": "real"})

            # AI-generated images
            ai_dir = model_dir / "ai"
            if ai_dir.exists():
                imgs = list(ai_dir.rglob("*.jpg"))[: self.max_per_model]
                for img in imgs:
                    samples.append({"path": str(img), "binary_label": 1, "method_label": method_label, "method": model_name})

        random.shuffle(samples)
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = Image.open(sample["path"]).convert("RGB")

        if self.transform:
            image = self.transform(image)
        else:
            from torchvision import transforms
            image = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.5]*3, [0.5]*3),
            ])(image)

        freq_map = self.face_extractor.extract_frequency_map(image)

        return {
            "image": image,
            "freq_map": freq_map,
            "binary_label": torch.tensor(sample["binary_label"], dtype=torch.long),
            "method_label": torch.tensor(sample["method_label"], dtype=torch.long),
            "method": sample["method"],
            "path": sample["path"],
        }


# ---------------------------------------------------------------------------
# Unified dataset for continual learning task sequence
# ---------------------------------------------------------------------------

TASK_SEQUENCE = [
    {"task_id": 0, "name": "FF++",         "dataset_cls": FF_PlusPlus,   "description": "GAN-based face swaps (FF++)"},
    {"task_id": 1, "name": "CelebDF",      "dataset_cls": CelebDF,       "description": "Improved celebrity face swaps"},
    {"task_id": 2, "name": "DFDC",         "dataset_cls": DFDC,          "description": "Unknown mixed methods (DFDC)"},
    {"task_id": 3, "name": "WildDeepfake", "dataset_cls": WildDeepfake,  "description": "Real-world internet deepfakes"},
    {"task_id": 4, "name": "Diffusion",    "dataset_cls": GenImage,      "description": "Diffusion model generated images"},
]
