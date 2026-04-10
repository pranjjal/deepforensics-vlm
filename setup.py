from setuptools import setup, find_packages

setup(
    name="deepforensics-vlm",
    version="0.1.0",
    description="Continuous Learning Framework for Real-World Deepfake Attribution using VLMs",
    author="Your Name",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.1.0",
        "transformers>=4.37.0",
        "peft>=0.9.0",
        "open-clip-torch>=2.24.0",
        "timm>=0.9.16",
        "facenet-pytorch>=2.5.3",
        "opencv-python-headless",
        "albumentations",
        "gradio>=4.21.0",
        "wandb",
        "hydra-core>=1.3.2",
    ],
    extras_require={
        "dev": ["pytest", "pytest-cov", "black", "isort", "flake8"],
    },
    entry_points={
        "console_scripts": [
            "deepforensics-train=src.train_continual:main",
            "deepforensics-demo=demo.app:main",
        ],
    },
)
