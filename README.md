# DDPM/DDIM cat diffusion

## Dataset

- Dataset: [`huggan/few-shot-cat`](https://huggingface.co/datasets/huggan/few-shot-cat)
- Data type: A small collection of cat images.
- Preprocessing: Resize to 64x64, random horizontal flip, convert to RGB, normalize pixels to the range [-1, 1].

## Model architecture

- Model: `diffusers.UNet2DModel`
- Input size: `3 x 64 x 64`
- Block channels: `(128, 128, 256, 256, 512, 512)`
- Attention blocks: `AttnDownBlock2D` and `AttnUpBlock2D`
- Diffusion scheduler: `DDPMScheduler` with `squaredcos_cap_v2`
- Training loop: `Accelerator`, gradient accumulation, gradient clipping, cosine learning-rate schedule with warmup
- Loss: `MSE(noise_pred, noise)`

## Run

Installing dependencies:

```bash
uv sync
```

Viewing loss curves, validation samples, and timing metrics in TensorBoard:

```bash
uv run tensorboard --logdir outputs/tensorboard
```

Training:

```bash
uv run python src/train.py
```

Generate DDPM:

```bash
uv run python src/sample.py --config-name sample
```

Generate DDIM:

```bash
uv run python src/sample.py --config-name sample_ddim
```

## Training Parameters

Basic parameters used in the code:

- Resolution: 64x64
- Batch size: 16
- Epochs: 750
- Learning rate: 1e-4
- LR schedule: cosine with warmup
- Training timesteps: 1000
- Augmentation: horizontal flip
- Validation sampling: every N epochs via eval_every in the config
- Checkpoints: `outputs/checkpoints/epoch-XXXX`
- TensorBoard logs: `outputs/tensorboard/`

## Results

DDPM and DDIM use the same trained model but differ in their sampling process. DDPM uses stochastic stepwise denoising. DDIM allows for a shorter deterministic trajectory, so it often generates faster but with lower quality.

See the [notebook](diffusion.ipynb) for generated samples and comparison of the two samplers at different number of steps.
