from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from diffusers import DDIMScheduler, DDPMScheduler
import hydra
from omegaconf import DictConfig, OmegaConf
from torch.utils.tensorboard import SummaryWriter

from diffusion_utils import (
    choose_device,
    load_checkpoint,
    sample_images,
    save_image_grid,
    seed_everything,
)


@dataclass
class CompareConfig:
    checkpoint: str = "outputs/checkpoints/latest"
    ddpm_steps: int = 1000
    ddim_steps: int = 100
    num_images: int = 16
    batch_size: int = 16
    output_dir: str = "outputs/samples/comparison"
    tensorboard_log_dir: str = "outputs/tensorboard/sampler-comparison"
    device: str = "auto"
    seed: int = 42


@hydra.main(version_base="1.3", config_path="../configs", config_name="compare")
def main(cfg: DictConfig) -> None:
    config = CompareConfig(**OmegaConf.to_container(cfg, resolve=True))
    seed_everything(config.seed)
    device = choose_device(config.device)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=config.tensorboard_log_dir)

    model, metadata = load_checkpoint(config.checkpoint, device)
    image_size = int(metadata.get("image_size", model.config.sample_size))
    scheduler_dir = Path(config.checkpoint) / "scheduler"

    results = []
    try:
        for method, scheduler_cls, steps in [
            ("ddpm", DDPMScheduler, config.ddpm_steps),
            ("ddim", DDIMScheduler, config.ddim_steps),
        ]:
            scheduler = (
                scheduler_cls.from_pretrained(scheduler_dir)
                if scheduler_dir.exists()
                else scheduler_cls()
            )
            images, elapsed = sample_images(
                model,
                scheduler,
                num_images=config.num_images,
                image_size=image_size,
                steps=steps,
                device=device,
                seed=config.seed,
                batch_size=config.batch_size,
            )
            grid_path = output_dir / f"{method}-{steps}-steps.png"
            save_image_grid(images, grid_path)
            seconds_per_image = elapsed / max(1, config.num_images)
            writer.add_images(f"samples/{method}", (images.clamp(-1, 1) + 1) / 2, steps)
            writer.add_scalar(f"sampling/{method}_seconds", elapsed, steps)
            writer.add_scalar(f"sampling/{method}_seconds_per_image", seconds_per_image, steps)
            result = {
                "method": method,
                "steps": steps,
                "num_images": config.num_images,
                "elapsed_seconds": elapsed,
                "seconds_per_image": seconds_per_image,
                "grid": str(grid_path),
            }
            results.append(result)
            print(
                f"{method.upper()}: {elapsed:.2f}s for {config.num_images} images at {steps} steps"
            )
    finally:
        writer.flush()
        writer.close()

    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"loaded comparison config:\n{OmegaConf.to_yaml(cfg)}")
    print(f"saved comparison metrics to {metrics_path}")


if __name__ == "__main__":
    main()
