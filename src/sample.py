from __future__ import annotations

from dataclasses import dataclass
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
class SampleConfig:
    checkpoint: str = "outputs/checkpoints/latest"
    method: str = "ddpm"
    steps: int = 100
    num_images: int = 16
    batch_size: int = 16
    output: str | None = None
    tensorboard_log_dir: str | None = "outputs/tensorboard/manual-samples"
    device: str = "auto"
    seed: int = 42


@hydra.main(version_base="1.3", config_path="../configs", config_name="sample")
def main(cfg: DictConfig) -> None:
    config = SampleConfig(**OmegaConf.to_container(cfg, resolve=True))
    if config.method not in {"ddpm", "ddim"}:
        raise ValueError("sample config 'method' must be either 'ddpm' or 'ddim'")

    seed_everything(config.seed)
    device = choose_device(config.device)
    model, metadata = load_checkpoint(config.checkpoint, device)
    scheduler_dir = Path(config.checkpoint) / "scheduler"
    scheduler_cls = DDPMScheduler if config.method == "ddpm" else DDIMScheduler
    scheduler = (
        scheduler_cls.from_pretrained(scheduler_dir)
        if scheduler_dir.exists()
        else scheduler_cls()
    )

    image_size = int(metadata.get("image_size", model.config.sample_size))
    images, elapsed = sample_images(
        model,
        scheduler,
        num_images=config.num_images,
        image_size=image_size,
        steps=config.steps,
        device=device,
        seed=config.seed,
        batch_size=config.batch_size,
    )

    output_path = config.output or f"outputs/samples/{config.method}-{config.steps}-steps.png"
    save_image_grid(images, output_path)
    if config.tensorboard_log_dir is not None:
        with SummaryWriter(log_dir=config.tensorboard_log_dir) as writer:
            writer.add_images(
                f"samples/{config.method}",
                (images.clamp(-1, 1) + 1) / 2,
                config.steps,
            )
            writer.add_scalar(f"sampling/{config.method}_seconds", elapsed, config.steps)
            writer.add_scalar(
                f"sampling/{config.method}_seconds_per_image",
                elapsed / max(1, config.num_images),
                config.steps,
            )
    print(f"loaded sample config:\n{OmegaConf.to_yaml(cfg)}")
    print(f"saved {config.num_images} {config.method.upper()} samples to {output_path}")
    print(
        f"generation time: {elapsed:.2f}s ({elapsed / max(1, config.num_images):.3f}s/image)"
    )


if __name__ == "__main__":
    main()
