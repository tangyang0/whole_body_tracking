# BeyondMimic Diffusion Pipeline

This document describes how to reproduce the guided diffusion controller from the BeyondMimic paper using the new
utilities added under `whole_body_tracking/diffusion`.

The workflow is split into four sequential stages:

1. **Reference preprocessing** – convert each `motion.npz` file into a base dataset with reference observations,
   proprioception, and state features.
2. **Motion VAE training** – learn a latent action space that reconstructs joint commands from reference inputs.
3. **Latent encoding** – run the trained VAE encoder on every frame to obtain latent trajectories for diffusion.
4. **Diffusion training & sampling** – fit the transformer diffusion model and run guided inference.

All scripts live in `scripts/diffusion` and operate on the system-level Python interpreter (no virtual environment is
required).

## 1. Build the base dataset

```bash
python scripts/diffusion/build_dataset.py \
  --motion-root artifacts/LAFAN1_Retargeting_Dataset-g1-dance1_subject1:v0 \
  --output-root outputs/diffusion/base \
  --anchor-index 0 \
  --body-count 30
```

This command iterates over every `*.npz` file under `--motion-root`, computes anchor-relative poses/velocities, and
stores per-frame arrays (`states`, `ref_obs`, `proprio`, `last_action`, `action`) under `--output-root`.

Key arguments:

- `--anchor-index`: index of the body used as the floating-base anchor (default `0`, torso for G1).
- `--body-count`: optional cap on the number of bodies to keep (useful when focusing on torso + limbs).

## 2. Train the motion VAE

```bash
python scripts/diffusion/train_vae.py \
  --dataset-root outputs/diffusion/base \
  --output outputs/diffusion/checkpoints/vae.pt \
  --epochs 80 --batch-size 4096 --latent-dim 96 --device cuda
```

The script automatically infers input dimensions from the dataset, trains the conditional VAE, and saves a checkpoint
containing weights + hyper-parameters (JSON sidecar for quick inspection).

## 3. Encode latents for diffusion

```bash
python scripts/diffusion/encode_latents.py \
  --dataset-root outputs/diffusion/base \
  --vae-checkpoint outputs/diffusion/checkpoints/vae.pt \
  --output-root outputs/diffusion/latent --batch-size 8192 --device cuda
```

Each file inside `outputs/diffusion/latent` now includes two arrays:

- `states`: anchor-relative conditioning features for every frame.
- `latents`: posterior means from the VAE encoder (one latent per frame).
- `actions` (optional): the original joint targets, preserved for diagnostics.

## 4. Train the diffusion transformer

```bash
python scripts/diffusion/train_diffusion.py \
  --dataset-root outputs/diffusion/latent \
  --output outputs/diffusion/checkpoints/diffusion.pt \
  --history 12 --horizon 16 --timesteps 20 --epochs 600 --batch-size 512 --device cuda
```

Internally, the script:

- Builds sliding windows of length `history + horizon` using `DiffusionDataset`.
- Samples DDPM timesteps via `NoiseScheduler` and optimizes an MSE loss between clean and predicted trajectories.
- Maintains an EMA copy of the weights (stored in the checkpoint and used automatically at inference time).

## 5. Guided sampling demo

```bash
python scripts/diffusion/sample_diffusion.py \
  --vae-checkpoint outputs/diffusion/checkpoints/vae.pt \
  --diffusion-checkpoint outputs/diffusion/checkpoints/diffusion.pt \
  --dataset-file outputs/diffusion/base/LAFAN1_Retargeting_Dataset-g1-dance1_subject1.npz \
  --target-vel 0.5 0.0 --device cuda
```

The sampler loads the latest `history` frames from the dataset, encodes them into latents, runs guided diffusion, and
prints the decoded action vector for the next control step. The `--target-vel` argument enables joystick-style planar
velocity guidance; omit it to run unguided sampling.

## Files added in this patch

- `whole_body_tracking/diffusion/preprocess.py`: feature extraction + dataset builder.
- `whole_body_tracking/diffusion/trainers.py`: reusable VAE & diffusion training helpers.
- `scripts/diffusion/*.py`: CLI entry points for every stage (build, train VAE, encode latents, train diffusion, sample).
- `docs/diffusion.md`: the document you are currently reading.

## Tips & troubleshooting

1. **Dimension mismatches** – ensure the `history`/`horizon` values used for dataset windows, diffusion training, and
   inference all match; otherwise the runtime will raise a descriptive error.
2. **Memory pressure** – adjust `--batch-size` (and optionally `--body-count`) if you hit CUDA OOM errors.
3. **Guidance gradients** – custom guidance functions can be defined in `diffusion/guidance.py` and passed to
   `DiffusionRuntime.step` for task-specific costs.
4. **System Python only** – all scripts run with the system-level interpreter; no conda/venv activation is required.

Following the steps above reproduces the diffusion controller described in BeyondMimic, from data preprocessing to
guided sampling.
