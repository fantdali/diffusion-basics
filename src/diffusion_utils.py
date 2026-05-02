from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch
from diffusers import DDIMScheduler, DDPMScheduler, UNet2DModel
from PIL import Image
from torchvision.utils import make_grid

SamplerMethod = Literal["ddpm", "ddim"]


@dataclass
class ModelConfig:
    image_size: int = 64
    in_channels: int = 3
    out_channels: int = 3
    layers_per_block: int = 2
    block_out_channels: tuple[int, ...] = (128, 128, 256, 256, 512, 512)
    down_block_types: tuple[str, ...] = (
        "DownBlock2D",
        "DownBlock2D",
        "DownBlock2D",
        "DownBlock2D",
        "AttnDownBlock2D",
        "DownBlock2D",
    )
    up_block_types: tuple[str, ...] = (
        "UpBlock2D",
        "AttnUpBlock2D",
        "UpBlock2D",
        "UpBlock2D",
        "UpBlock2D",
        "UpBlock2D",
    )


def choose_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_model(config: ModelConfig) -> UNet2DModel:
    return UNet2DModel(
        sample_size=config.image_size,
        in_channels=config.in_channels,
        out_channels=config.out_channels,
        layers_per_block=config.layers_per_block,
        block_out_channels=config.block_out_channels,
        down_block_types=config.down_block_types,
        up_block_types=config.up_block_types,
    )


def create_scheduler(
    method: SamplerMethod, num_train_timesteps: int
) -> DDPMScheduler | DDIMScheduler:
    scheduler_cls = DDPMScheduler if method == "ddpm" else DDIMScheduler
    return scheduler_cls(
        num_train_timesteps=num_train_timesteps,
        beta_schedule="squaredcos_cap_v2",
        prediction_type="epsilon",
    )


def image_tensor_to_pil_grid(
    images: torch.Tensor, nrow: int | None = None
) -> Image.Image:
    images = (images.detach().cpu().clamp(-1, 1) + 1) / 2
    if nrow is None:
        nrow = max(1, int(math.sqrt(images.shape[0])))
    grid = make_grid(images, nrow=nrow, padding=2)
    grid = (grid.clamp(0, 1) * 255).to(torch.uint8)
    array = grid.permute(1, 2, 0).numpy()
    return Image.fromarray(array)


def save_image_grid(
    images: torch.Tensor, path: str | Path, nrow: int | None = None
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image_tensor_to_pil_grid(images, nrow=nrow).save(path)


@torch.no_grad()
def sample_images(
    model: UNet2DModel,
    scheduler: DDPMScheduler | DDIMScheduler,
    *,
    num_images: int,
    image_size: int,
    steps: int,
    device: torch.device,
    seed: int,
    batch_size: int = 16,
) -> tuple[torch.Tensor, float]:
    model.eval()
    all_images: list[torch.Tensor] = []
    started_at = time.perf_counter()

    for batch_start in range(0, num_images, batch_size):
        current_batch = min(batch_size, num_images - batch_start)
        generator = torch.Generator(device="cpu").manual_seed(seed + batch_start)
        images = torch.randn(
            (current_batch, model.config.in_channels, image_size, image_size),
            generator=generator,
            device="cpu",
        ).to(device)

        scheduler.set_timesteps(steps, device=device)
        for timestep in scheduler.timesteps:
            noise_pred = model(images, timestep).sample
            images = scheduler.step(noise_pred, timestep, images).prev_sample

        all_images.append(images.cpu())

    elapsed_seconds = time.perf_counter() - started_at
    return torch.cat(all_images, dim=0), elapsed_seconds


def save_checkpoint(
    checkpoint_dir: str | Path,
    model: UNet2DModel,
    scheduler: DDPMScheduler,
    *,
    config: ModelConfig,
    metadata: dict,
) -> None:
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(checkpoint_dir / "unet")
    scheduler.save_pretrained(checkpoint_dir / "scheduler")
    (checkpoint_dir / "model_config.json").write_text(
        json.dumps(asdict(config), indent=2), encoding="utf-8"
    )
    (checkpoint_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def load_checkpoint(
    checkpoint_dir: str | Path, device: torch.device
) -> tuple[UNet2DModel, dict]:
    checkpoint_dir = Path(checkpoint_dir)
    unet_dir = checkpoint_dir / "unet"
    if not unet_dir.exists():
        unet_dir = checkpoint_dir
    model = UNet2DModel.from_pretrained(unet_dir).to(device)
    metadata_path = checkpoint_dir / "metadata.json"
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.exists()
        else {}
    )
    return model, metadata


def update_latest_checkpoint(checkpoint_dir: Path, latest_dir: Path) -> None:
    latest_dir.parent.mkdir(parents=True, exist_ok=True)
    if latest_dir.exists() or latest_dir.is_symlink():
        if latest_dir.is_symlink() or latest_dir.is_file():
            latest_dir.unlink()
        else:
            marker = latest_dir / ".managed-latest"
            if marker.exists():
                for child in latest_dir.iterdir():
                    if child.is_file() or child.is_symlink():
                        child.unlink()
                latest_dir.rmdir()
            else:
                return
    try:
        latest_dir.symlink_to(checkpoint_dir.name, target_is_directory=True)
    except OSError:
        latest_dir.mkdir(parents=True, exist_ok=True)
        (latest_dir / ".managed-latest").write_text(
            str(checkpoint_dir), encoding="utf-8"
        )
