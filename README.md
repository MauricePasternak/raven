# RAVEN

### IMPORTANT NOTE: RAVEN was trained on different modality images denoised with FONDUE (FONDUE_LT from https://github.com/waadgo/FONDUE). It is recommended to denoise them first with FONDUE, as performance was not measured on other denoising methods (nor on non-denoised images) 
The repository contains no raw MRI volumes or HDF5 training data.

This is research software, not a clinical device.  Validate image geometry,
intensity behavior, and output quality for the specific data before using any
result in a scientific analysis.

## Repository layout

| Path | Purpose |
| --- | --- |
| `inference.py` | Latest v18 inference entry point used by the RAVEN v1.3 SIF image (to be added in a future release). |
| `train.py` | Root-level training entry point (the portable name for `main_hdf5_3d_v6_5.py`). |
| `configs/raven.yaml` | v18 inference model configuration. |
| `configs/raven_*.yaml` | Eight historical training configuration proxies with portable manifest paths. |
| `checkpoints/` | Zenodo payload destination; its manifest identifies one selected checkpoint per network architecture. |
| `data_generation/` | NIfTI-to-HDF5 preparation and manifest-building utilities. |

## Install v18 inference with uv

The lockfile targets Linux x86-64 with Python 3.14, PyTorch 2.14.1 and
torchvision 0.29.1 (CUDA 13.2 builds). Install [uv](https://docs.astral.sh/uv/),
then run from the checkout:

```bash
uv sync --locked
uv run --locked raven --help
```

The environment takes about 4 GB on disk, plus uv's cache. CUDA inference
requires a compatible NVIDIA driver; the lock supplies the CUDA userspace
libraries, so a system CUDA toolkit is unnecessary. For CPU inference use
`raven --device cpu`.
The low-level `python inference.py` also accepts `--no_cuda`.

## Inference

Use existing copies of `raven.ckpt` from [Zenodo](https://zenodo.org/records/21999063)
and the cached torchvision `vgg16-397923af.pth`. The published model's loader
reads these files locally and uses the bundled LPIPS weights. Set `--model_path`
to the directory containing `raven.ckpt` and `TORCH_HOME` to the directory
containing `hub/checkpoints/vgg16-397923af.pth`.

```bash
RAVEN_ASSETS=/path/to/raven-assets
TORCH_HOME="$RAVEN_ASSETS/torch" \
uv run --locked --offline python inference.py \
  --in_name input_fondue.nii.gz \
  --out_name output_raven.nii.gz \
  --name raven \
  --model_path "$RAVEN_ASSETS/checkpoints" \
  --scale_xyz 2,2,2
```

`--offline` tells uv to use installed or cached packages. You can omit
`--model_path` if `raven.ckpt` is in the checkout's `checkpoints/` directory.
If you have the published flat `checkpoints.zip` archive, extract `raven.ckpt`
into that directory.

The installable Typer command accepts the same asset layout, works outside the
checkout and never downloads weights at runtime:

```sh
uv run --locked raven -i T1w_fondue.nii.gz -o raven.nii.gz --assets-dir "$RAVEN_ASSETS" --dry-run
```

Remove `--dry-run` to use CUDA or replace it with `--device cpu`. For a common installation set
`MRI_RESTORATION_ASSETS` and put the files under `raven/checkpoints/raven.ckpt`
and `raven/torch/hub/checkpoints/vgg16-397923af.pth` beneath that directory.
`--voxel-size 0.7` requests exact 0.7 mm spacing before inference when it is
within a single 1x–2x stage. The default remains 2x.

Inference defaults to batch size 1. `--channels_last_3d` changes convolution
and patch memory layout. `--cudnn_benchmark` enables CUDA convolution
autotuning, which can increase warm-up time and workspace use. Both are
independent, off by default, and should be benchmarked on the target GPU.

Write to a new output path: inference can overwrite an existing output.
SimpleITK preserves image geometry. CLI scale values use `x,y,z`; patch
sizes and strides use `Z,Y,X`. Continuous MRI intensities use linear
interpolation by default. A float64 final volume is stored as float32 only
if every voxel is exactly representable in float32.

## Training

Historical training and `infer.py` use the separate Python 3.10 environment
described by `requirements-raven.txt` (`python -m pip install -r requirements-raven.txt`).

Prepare local data first.  The CSV's first column must contain one NIfTI path
per row; accepted headers are `path`, `file`, `filename`, `image`, or `nifti`.
The supplied manifests are intentionally empty, so no training starts until
you generate HDF5 data and rebuild them.

```bash
python data_generation/create_hdf5.py \
  --input-csv inputs/train.csv \
  --output data/hdf5/train/train.hdf5
python data_generation/create_hdf5.py \
  --input-csv inputs/val.csv \
  --output data/hdf5/val/val.hdf5
python data_generation/build_manifests.py --require-nonempty

python train.py \
  --base configs/raven_f2_nfg64_nfd64_dw1e-1_lpw2.0_l1w0.0_lrgtod0.5_3dlpips_AEv5_gan_finetune.yaml \
  --train True --no-test True
```

The eight training YAML files are best-matched central configuration proxies:
none of the historical runs saved a run-local YAML.  They are suitable for
reproducible starting points, not proof of exactly how every archived run was
launched.  Read `configs/README.md` before comparing their losses.
