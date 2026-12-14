import math
from pathlib import Path
from typing import Annotated

import nibabel as nib
import numpy as np
import typer
from restoration_common.cli import (
    Batch,
    Device,
    DryRun,
    GPU,
    GpuLock,
    Geometry,
    Input,
    Mask,
    OutputFile,
    Radius,
    Threads,
    application,
    asset_root,
)
from restoration_common.grid import affine_mm
from restoration_common.runner import restore


app = application()


@app.command()
def raven_sr(
    input: Input,
    output_file: OutputFile,
    batch_size: Batch = 1,
    threads: Threads = 4,
    device: Device = "cuda",
    gpu_id: GPU = 0,
    gpu_lock: GpuLock = None,
    seed: Annotated[
        int,
        typer.Option(min=0, max=4294967295, help="NumPy and PyTorch seed.", rich_help_panel="Execution"),
    ] = 20261129,
    voxel_size: Annotated[
        float | None,
        typer.Option(
            help="Exact isotropic output spacing in mm; default is 2x.", rich_help_panel="Input / output"
        ),
    ] = None,
    assets_dir: Annotated[
        Path | None,
        typer.Option(
            help="Directory containing checkpoints/ and torch/.", rich_help_panel="Input / output"
        ),
    ] = None,
    output_mask: Mask = None,
    geometry: Geometry = "auto",
    mask_geometry: Geometry = "auto",
    mask_dilate_mm: Radius = 0,
    dry_run: DryRun = False,
):
    """Super-resolve a 3D MRI with the pretrained RAVEN model."""

    def expected_grid(image):
        affine = affine_mm(image)
        spacing = nib.affines.voxel_sizes(affine)
        if voxel_size is not None and (
            not math.isfinite(voxel_size)
            or not np.all((spacing / 2 <= voxel_size) & (voxel_size <= spacing))
        ):
            raise ValueError("--voxel-size must be between 1x and 2x upsampling on every axis")
        scale = np.full(3, 2.0) if voxel_size is None else spacing / voxel_size
        affine[:3, :3] /= scale
        return tuple(round(n * s) for n, s in zip(image.shape, scale)), affine

    def backend(source, output):
        assets = (assets_dir or asset_root() / "raven").expanduser().resolve()
        for rel in ("checkpoints/raven.ckpt", "torch/hub/checkpoints/vgg16-397923af.pth"):
            path = assets / rel
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(
                    f"Missing RAVEN weights: {path}. Stage the published weights or pass --assets-dir."
                )
        geometry = (
            ["--scale_xyz", "2,2,2"]
            if voxel_size is None
            else [
                "--target_voxel_size_xyz",
                ",".join([str(voxel_size)] * 3),
                "--exact_output_spacing",
            ]
        )
        return [
            "raven_inference.worker",
            assets,
            seed,
            "--in_name",
            source,
            "--out_name",
            output,
            "--name",
            assets / "checkpoints/raven.ckpt",
            "--published_config",
            *geometry,
            "--cpu_threads",
            threads,
            "--cpu_interop_threads",
            1,
            "--num_workers",
            0,
            "--batch_size",
            batch_size,
        ]

    restore(
        input,
        output_file,
        expected_grid=expected_grid,
        backend=backend,
        device=device,
        gpu_id=gpu_id,
        gpu_lock=gpu_lock,
        threads=threads,
        output_mask=output_mask,
        geometry=geometry,
        mask_geometry=mask_geometry,
        mask_dilate_mm=mask_dilate_mm,
        dry_run=dry_run,
    )
