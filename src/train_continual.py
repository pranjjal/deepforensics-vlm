"""
Main training entry point for DeepForensics-VLM continual learning.

Usage:
    python -m src.train_continual                  # uses default configs
    python -m src.train_continual --help           # see all options

    # Full continual training run:
    python -m src.train_continual \\
        --config configs/model.yaml \\
        --train_config configs/training.yaml \\
        --data_config configs/data.yaml \\
        --output_dir outputs/run_01

    # Single-task training (for debugging):
    python -m src.train_continual --single_task 0  # only task 0 (FF++)
"""

import argparse
import yaml
from pathlib import Path
import torch
from rich.console import Console

console = Console()


def load_yaml(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_task_configs(data_cfg: dict, train_cfg: dict):
    """Build train/val datasets for each task."""
    from src.data.augmentations import get_forensics_train_transform, get_val_transform
    from src.data.datasets import FF_PlusPlus, CelebDF, DFDC, WildDeepfake, GenImage

    train_t = get_forensics_train_transform(train_cfg["training"]["image_size"])
    val_t = get_val_transform(train_cfg["training"]["image_size"])

    dataset_builders = {
        "ff_plusplus": lambda split, t: FF_PlusPlus(
            root=data_cfg["data"]["ff_root"],
            split=split,
            compression=data_cfg["data"]["ff_compression"],
            transform=t,
        ),
        "celeb_df": lambda split, t: CelebDF(
            root=data_cfg["data"]["celeb_df_root"],
            split=split,
            transform=t,
        ),
        "dfdc": lambda split, t: DFDC(
            root=data_cfg["data"]["dfdc_root"],
            split=split,
            transform=t,
        ),
        "wild_deepfake": lambda split, t: WildDeepfake(
            root=data_cfg["data"]["wild_root"],
            split=split,
            transform=t,
        ),
        "genimage": lambda split, t: GenImage(
            root=data_cfg["data"]["genimage_root"],
            split=split,
            transform=t,
        ),
    }

    task_configs = []
    for task_info in data_cfg["data"]["task_sequence"]:
        dataset_name = task_info["dataset"]
        if dataset_name not in dataset_builders:
            console.print(f"[yellow]Warning: unknown dataset {dataset_name}, skipping")
            continue

        console.print(f"  Loading task {task_info['task_id']}: {task_info['name']} ({dataset_name})")
        train_ds = dataset_builders[dataset_name]("train", train_t)
        val_ds = dataset_builders[dataset_name]("val", val_t)

        task_configs.append({
            "task_id": task_info["task_id"],
            "name": task_info["name"],
            "train_dataset": train_ds,
            "val_dataset": val_ds,
        })

    return task_configs


def main():
    parser = argparse.ArgumentParser(description="DeepForensics-VLM Continual Training")
    parser.add_argument("--config", default="configs/model.yaml", help="Model config")
    parser.add_argument("--train_config", default="configs/training.yaml", help="Training config")
    parser.add_argument("--data_config", default="configs/data.yaml", help="Data config")
    parser.add_argument("--output_dir", default="outputs/run", help="Output directory")
    parser.add_argument("--checkpoint", default=None, help="Resume from checkpoint")
    parser.add_argument("--single_task", type=int, default=None, help="Train only this task (0-indexed)")
    parser.add_argument("--no_wandb", action="store_true", help="Disable WandB logging")
    args = parser.parse_args()

    # Load configs
    model_cfg = load_yaml(args.config)
    train_cfg = load_yaml(args.train_config)
    data_cfg = load_yaml(args.data_config)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    console.rule("[bold cyan]DeepForensics-VLM: Continual Training")
    console.print(f"  Output dir:  {output_dir}")
    console.print(f"  Device:      {'cuda' if torch.cuda.is_available() else 'cpu'}")

    # Build model
    from src.models.deepforensics import DeepForensicsVLM
    model = DeepForensicsVLM(
        embed_dim=model_cfg["model"]["embed_dim"],
        clip_model=model_cfg["model"]["clip_model"],
        clip_pretrained=model_cfg["model"]["clip_pretrained"],
        use_lora=model_cfg["model"]["use_lora"],
        lora_r=model_cfg["model"]["lora_r"],
        use_vlm=model_cfg["model"]["use_vlm"],
    )

    if args.checkpoint:
        model.load_checkpoint(args.checkpoint)

    model.print_parameter_summary()

    # Build datasets
    console.print("\n[bold]Loading datasets...")
    task_configs = build_task_configs(data_cfg, train_cfg)

    if args.single_task is not None:
        task_configs = [t for t in task_configs if t["task_id"] == args.single_task]
        console.print(f"[yellow]Single task mode: task {args.single_task}")

    # Build trainer
    from src.continual.trainer import ContinualTrainer
    t_cfg = train_cfg["training"]

    trainer = ContinualTrainer(
        model=model,
        checkpoints_dir=str(output_dir / "checkpoints"),
        buffer_capacity=t_cfg["buffer_capacity"],
        ewc_lambda=t_cfg["ewc_lambda"],
        replay_batch_size=t_cfg["replay_batch_size"],
        learning_rate=t_cfg["learning_rate"],
        weight_decay=t_cfg["weight_decay"],
        epochs_per_task=t_cfg["epochs_per_task"],
        use_wandb=not args.no_wandb,
        project_name=t_cfg["wandb_project"],
    )

    # Train
    trainer.train_all_tasks(task_configs, num_workers=t_cfg["num_workers"])

    console.print(f"\n[bold green]Training complete! Results saved to {output_dir}")


if __name__ == "__main__":
    main()
