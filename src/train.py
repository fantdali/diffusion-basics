from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from datasets import load_dataset
from diffusers import DDPMPipeline, DDPMScheduler, UNet2DModel
from diffusers.optimization import get_cosine_schedule_with_warmup
from diffusers.utils import make_image_grid
import hydra
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from torch.utils.data import ConcatDataset
from torchvision import transforms
from torchvision.transforms.functional import pil_to_tensor
from tqdm.auto import tqdm

from diffusion_utils import (
    ModelConfig,
    create_model,
    create_scheduler,
    seed_everything,
    update_latest_checkpoint,
)


@dataclass
class TrainingConfig:
    dataset: str = "huggan/few-shot-cat"
    split: str = "train"
    image_size: int = 64
    repeat_dataset: int = 1
    random_horizontal_flip: bool = True
    random_resized_crop: bool = False
    random_crop_scale_min: float = 0.85
    color_jitter: float = 0.0
    epochs: int = 10
    batch_size: int = 16
    learning_rate: float = 1e-4
    lr_warmup_steps: int = 50
    num_train_timesteps: int = 1000
    max_train_samples: int | None = None
    eval_every: int = 1
    save_model_every: int = 1
    sample_steps: int = 100
    num_eval_images: int = 16
    output_dir: str = "outputs"
    run_name: str | None = None
    resume_from_checkpoint: str | None = None
    mixed_precision: str = "no"
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    seed: int = 42

    def resolved_run_name(self) -> str:
        return self.run_name or (
            f"cat-ddpm_size-{self.image_size}_steps-{self.num_train_timesteps}_seed-{self.seed}"
        )


def build_dataset(
    config: TrainingConfig,
):
    dataset = load_dataset(config.dataset, split=config.split)
    if config.max_train_samples is not None:
        dataset = dataset.shuffle(seed=42).select(
            range(min(config.max_train_samples, len(dataset)))
        )

    image_column = (
        "image" if "image" in dataset.column_names else dataset.column_names[0]
    )
    preprocess_steps = []
    if config.random_resized_crop:
        preprocess_steps.append(
            transforms.RandomResizedCrop(
                config.image_size,
                scale=(config.random_crop_scale_min, 1.0),
                ratio=(0.9, 1.1),
            )
        )
    else:
        preprocess_steps.append(
            transforms.Resize((config.image_size, config.image_size))
        )
    if config.random_horizontal_flip:
        preprocess_steps.append(transforms.RandomHorizontalFlip())
    if config.color_jitter > 0:
        preprocess_steps.append(
            transforms.ColorJitter(
                brightness=config.color_jitter,
                contrast=config.color_jitter,
                saturation=config.color_jitter,
                hue=min(0.1, config.color_jitter / 2),
            )
        )
    preprocess_steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )
    preprocess = transforms.Compose(preprocess_steps)

    def transform_batch(examples):
        images = [preprocess(image.convert("RGB")) for image in examples[image_column]]
        return {"pixel_values": images}

    dataset.set_transform(transform_batch)
    if config.repeat_dataset <= 1:
        return dataset
    return ConcatDataset([dataset] * config.repeat_dataset)


def collate_fn(examples: list[dict]) -> dict[str, torch.Tensor]:
    return {"images": torch.stack([example["pixel_values"] for example in examples])}


def pil_images_to_tensorboard_batch(images) -> torch.Tensor:
    tensors = [pil_to_tensor(image).float() / 255 for image in images]
    return torch.stack(tensors)


def evaluate(
    config: TrainingConfig, epoch: int, pipeline: DDPMPipeline
) -> tuple[torch.Tensor, Path]:
    pipeline.scheduler.set_timesteps(config.sample_steps)
    images = pipeline(
        batch_size=config.num_eval_images,
        generator=torch.Generator(device="cpu").manual_seed(config.seed + epoch),
        num_inference_steps=config.sample_steps,
    ).images

    rows = max(1, int(config.num_eval_images**0.5))
    cols = max(1, (config.num_eval_images + rows - 1) // rows)
    image_grid = make_image_grid(images, rows=rows, cols=cols)
    sample_dir = Path(config.output_dir) / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    sample_path = sample_dir / f"validation-epoch-{epoch + 1:04d}.png"
    image_grid.save(sample_path)
    return pil_images_to_tensorboard_batch(images), sample_path


def save_pipeline_checkpoint(
    config: TrainingConfig,
    epoch: int,
    global_step: int,
    average_epoch_loss: float,
    pipeline: DDPMPipeline,
) -> Path:
    checkpoint_root = Path(config.output_dir) / "checkpoints"
    checkpoint_dir = checkpoint_root / f"epoch-{epoch + 1:04d}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    pipeline.save_pretrained(checkpoint_dir)
    metadata = {
        "dataset": config.dataset,
        "split": config.split,
        "epoch": epoch + 1,
        "global_step": global_step,
        "average_epoch_loss": average_epoch_loss,
        "num_train_timesteps": config.num_train_timesteps,
        "image_size": config.image_size,
        "repeat_dataset": config.repeat_dataset,
        "seed": config.seed,
        "tensorboard_run": str(
            Path(config.output_dir) / "tensorboard" / config.resolved_run_name()
        ),
    }
    (checkpoint_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    update_latest_checkpoint(checkpoint_dir, checkpoint_root / "latest")
    return checkpoint_dir


def load_resume_checkpoint(
    config: TrainingConfig, steps_per_epoch: int
) -> tuple[UNet2DModel, DDPMScheduler, int, int]:
    if config.resume_from_checkpoint is None:
        model_config = ModelConfig(image_size=config.image_size)
        model = create_model(model_config)
        noise_scheduler = create_scheduler("ddpm", config.num_train_timesteps)
        return model, noise_scheduler, 0, 0

    checkpoint_dir = Path(config.resume_from_checkpoint)
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {checkpoint_dir}")

    unet_dir = checkpoint_dir / "unet"
    scheduler_dir = checkpoint_dir / "scheduler"
    if not unet_dir.exists():
        raise FileNotFoundError(f"Checkpoint does not contain a saved UNet: {unet_dir}")

    model = UNet2DModel.from_pretrained(unet_dir)
    noise_scheduler = (
        DDPMScheduler.from_pretrained(scheduler_dir)
        if scheduler_dir.exists()
        else create_scheduler("ddpm", config.num_train_timesteps)
    )

    metadata_path = checkpoint_dir / "metadata.json"
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.exists()
        else {}
    )
    start_epoch = int(metadata.get("epoch", 0))
    global_step = int(metadata.get("global_step", start_epoch * steps_per_epoch))
    print(
        f"resuming from {checkpoint_dir}: start_epoch={start_epoch}, global_step={global_step}"
    )
    return model, noise_scheduler, start_epoch, global_step


def train_loop(
    config: TrainingConfig,
    model: torch.nn.Module,
    noise_scheduler,
    optimizer: torch.optim.Optimizer,
    train_dataloader: DataLoader,
    lr_scheduler,
    *,
    start_epoch: int = 0,
    start_global_step: int = 0,
) -> None:
    accelerator = Accelerator(
        mixed_precision=config.mixed_precision,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        log_with="tensorboard",
        project_dir=os.path.join(config.output_dir, "tensorboard"),
    )

    if accelerator.is_main_process:
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)
        accelerator.init_trackers(config.resolved_run_name(), config=asdict(config))

    model, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, lr_scheduler
    )

    if start_epoch >= config.epochs:
        accelerator.print(
            f"checkpoint is already at epoch {start_epoch}; target epochs={config.epochs}"
        )
        accelerator.end_training()
        return

    global_step = start_global_step
    for epoch in range(start_epoch, config.epochs):
        progress_bar = tqdm(
            total=len(train_dataloader),
            disable=not accelerator.is_local_main_process,
            desc=f"Epoch {epoch + 1}/{config.epochs}",
        )
        epoch_loss = 0.0

        for batch in train_dataloader:
            clean_images = batch["images"]
            noise = torch.randn(clean_images.shape, device=clean_images.device)
            timesteps = torch.randint(
                0,
                noise_scheduler.config.num_train_timesteps,
                (clean_images.shape[0],),
                device=clean_images.device,
                dtype=torch.int64,
            )
            noisy_images = noise_scheduler.add_noise(clean_images, noise, timesteps)

            with accelerator.accumulate(model):
                noise_pred = model(noisy_images, timesteps, return_dict=False)[0]
                loss = F.mse_loss(noise_pred, noise)
                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(
                        model.parameters(), config.max_grad_norm
                    )
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            loss_value = loss.detach().item()
            epoch_loss += loss_value
            logs = {
                "loss": loss_value,
                "lr": lr_scheduler.get_last_lr()[0],
                "step": global_step,
            }
            progress_bar.update(1)
            progress_bar.set_postfix(**logs)
            accelerator.log(logs, step=global_step)
            global_step += 1

        progress_bar.close()
        average_epoch_loss = epoch_loss / max(1, len(train_dataloader))
        accelerator.log({"epoch_loss": average_epoch_loss}, step=epoch + 1)

        if accelerator.is_main_process:
            pipeline = DDPMPipeline(
                unet=accelerator.unwrap_model(model),
                scheduler=noise_scheduler,
            )
            pipeline = pipeline.to(accelerator.device)

            if config.eval_every > 0 and (
                (epoch + 1) % config.eval_every == 0 or epoch == config.epochs - 1
            ):
                sample_batch, sample_path = evaluate(config, epoch, pipeline)
                tracker = accelerator.get_tracker("tensorboard")
                tracker.writer.add_images(
                    "samples/ddpm_validation",
                    sample_batch,
                    epoch + 1,
                    dataformats="NCHW",
                )
                accelerator.log(
                    {"samples/ddpm_validation_epoch": epoch + 1},
                    step=epoch + 1,
                )
                accelerator.print(f"saved validation grid to {sample_path}")

            if config.save_model_every > 0 and (
                (epoch + 1) % config.save_model_every == 0 or epoch == config.epochs - 1
            ):
                checkpoint_dir = save_pipeline_checkpoint(
                    config,
                    epoch,
                    global_step,
                    average_epoch_loss,
                    pipeline,
                )
                accelerator.print(f"saved checkpoint to {checkpoint_dir}")

    accelerator.end_training()


@hydra.main(version_base="1.3", config_path="../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    config = TrainingConfig(**OmegaConf.to_container(cfg, resolve=True))
    seed_everything(config.seed)

    dataset = build_dataset(config)
    dataloader = DataLoader(
        dataset, batch_size=config.batch_size, shuffle=True, collate_fn=collate_fn
    )

    model, noise_scheduler, start_epoch, start_global_step = load_resume_checkpoint(
        config, steps_per_epoch=len(dataloader)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    if start_global_step > 0:
        for parameter_group in optimizer.param_groups:
            parameter_group.setdefault("initial_lr", config.learning_rate)
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=config.lr_warmup_steps,
        num_training_steps=len(dataloader) * config.epochs,
        last_epoch=start_global_step - 1,
    )

    print(f"loaded training config:\n{OmegaConf.to_yaml(cfg)}")
    train_loop(
        config,
        model,
        noise_scheduler,
        optimizer,
        dataloader,
        lr_scheduler,
        start_epoch=start_epoch,
        start_global_step=start_global_step,
    )
    latest_checkpoint = Path(config.output_dir) / "checkpoints/latest"
    if latest_checkpoint.exists() or latest_checkpoint.is_symlink():
        print(f"training complete; latest checkpoint: {latest_checkpoint}")
    else:
        print(
            "training complete; no checkpoint was saved because --save-model-every is 0"
        )
    print(f"tensorboard logs: {Path(config.output_dir) / 'tensorboard'}")


if __name__ == "__main__":
    main()
