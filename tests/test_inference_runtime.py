"""Small, asset-free checks for the standalone v18 runtime."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import inference
from taming.modules.diffusionmodules import model


class AttentionTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(25)
        self.query = torch.randn(2, 8, 7, generator=generator).transpose(1, 2)
        self.key = torch.randn(2, 8, 3, generator=generator).transpose(1, 2)
        self.value = torch.randn(2, 8, 3, generator=generator).transpose(1, 2)
        self.expected = F.scaled_dot_product_attention(self.query, self.key, self.value)

    def test_efficient_dispatch_uses_rank_four_with_contiguous_channels(self):
        def simulate_efficient(query, key, value):
            self.assertTrue(torch.backends.cuda.mem_efficient_sdp_enabled())
            self.assertFalse(torch.backends.cuda.math_sdp_enabled())
            self.assertEqual(query.shape, (2, 1, 7, 8))
            self.assertEqual(key.shape, (2, 1, 3, 8))
            self.assertEqual(key.shape, value.shape)
            self.assertTrue(all(tensor.stride(-1) == 1 for tensor in (query, key, value)))
            scores = query @ key.transpose(-2, -1) / query.shape[-1] ** 0.5
            return scores.softmax(dim=-1) @ value

        with (
            patch.object(model, "can_use_efficient_attention", return_value=True),
            patch.object(F, "scaled_dot_product_attention", side_effect=simulate_efficient),
        ):
            actual = model._eval_fp32_attention(self.query, self.key, self.value)
        torch.testing.assert_close(actual, self.expected)

    def test_math_fallback_splits_queries_and_keeps_all_keys(self):
        with (
            patch.object(model, "can_use_efficient_attention", return_value=False),
            patch.object(model, "_ATTENTION_SCORE_BYTES", 48),
            patch.object(F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention) as sdpa,
        ):
            actual = model._eval_fp32_attention(self.query, self.key, self.value)
        self.assertEqual([call.args[0].shape[-2] for call in sdpa.call_args_list], [2, 2, 2, 1])
        for call in sdpa.call_args_list:
            self.assertEqual(call.args[0].dtype, torch.float32)
            torch.testing.assert_close(call.args[1].squeeze(1), self.key)
            torch.testing.assert_close(call.args[2].squeeze(1), self.value)
        torch.testing.assert_close(actual, self.expected)


class FinalImageTests(unittest.TestCase):
    def test_compacts_only_exact_values_and_keeps_geometry_and_metadata(self):
        values = np.array([0.0, -0.0, 1.5, -2.25], dtype=np.float64).reshape(1, 2, 2)
        image = sitk.GetImageFromArray(values)
        image.SetSpacing((0.5, 1.5, 2.5))
        image.SetOrigin((1.0, 2.0, 3.0))
        image.SetDirection((0, -1, 0, 1, 0, 0, 0, 0, 1))
        image.SetMetaData("example", "retained")
        compact = inference._compact_final_image(image)
        self.assertEqual(compact.GetPixelID(), sitk.sitkFloat32)
        self.assertTrue(compact.IsSameImageGeometryAs(image))
        self.assertEqual(compact.GetMetaData("example"), "retained")
        restored = sitk.GetArrayViewFromImage(compact).astype(np.float64)
        np.testing.assert_array_equal(restored.view(np.uint64), values.view(np.uint64))

        # A one-ULP float64 change must prevent compaction.
        values[0, 1, 0] = np.nextafter(1.5, 2.0)
        inexact = sitk.GetImageFromArray(values)
        self.assertIs(inference._compact_final_image(inexact), inexact)


class InferenceOptionsTests(unittest.TestCase):
    def test_exact_spacing_keeps_the_requested_grid_for_noninteger_scale(self):
        image = sitk.Image([17, 19, 23], sitk.sitkFloat32)
        args = SimpleNamespace(geometry_mode="target_voxel_size_xyz", target_voxel_size_xyz=(0.7,) * 3, cascade_max_step=2.)
        original = inference._resolve_geometry_spec(args, image)
        self.assertNotEqual(original.resolved_target_voxel_size_xyz, (0.7,) * 3)
        args.exact_output_spacing = True
        exact = inference._resolve_geometry_spec(args, image)
        result = inference._resample_sitk_image(image, exact.resolved_scale_xyz, 1)
        self.assertEqual(result.GetSpacing(), (0.7,) * 3)
        self.assertEqual(result.GetSize(), exact.resolved_output_size_xyz)
        self.assertEqual(result.GetOrigin(), image.GetOrigin())

    def test_layout_and_benchmark_flags_are_independent(self):
        argv = ["inference.py", "--in_name", "input.nii.gz", "--out_name", "output.nii.gz", "--name", "raven"]
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "get_device_name", return_value="test CUDA device"),
            patch.object(inference, "_resolve_runtime_resources", side_effect=lambda args: args),
        ):
            for flags, expected_format, expected_benchmark in (
                ([], torch.preserve_format, False),
                (["--channels_last_3d"], torch.channels_last_3d, False),
                (["--cudnn_benchmark"], torch.preserve_format, True),
            ):
                with patch.object(sys, "argv", argv + flags):
                    args = inference.options_parse()
                    self.assertEqual(args.batch_size, 1)
                    self.assertEqual(args.patch_memory_format, expected_format)
                    self.assertEqual(args.cudnn_benchmark, expected_benchmark)

    def test_layout_conversion_leaves_uninitialized_auxiliary_layers_alone(self):
        conv = torch.nn.Conv3d(2, 3, 3)
        original = conv.weight.detach().clone()
        lazy_conv = torch.nn.LazyConv3d(2, 1)
        inference._convert_inference_conv3d_weights(torch.nn.Sequential(conv, lazy_conv))
        self.assertTrue(conv.weight.is_contiguous(memory_format=torch.channels_last_3d))
        torch.testing.assert_close(conv.weight, original, rtol=0, atol=0)
        self.assertTrue(lazy_conv.has_uninitialized_params())

    def test_cudnn_benchmark_is_restored_on_error(self):
        def fail_during_inference(args):
            self.assertTrue(torch.backends.cudnn.benchmark)
            raise RuntimeError("test inference failure")

        with (
            patch.object(torch.backends, "cudnn", SimpleNamespace(benchmark=False)),
            patch.object(inference, "options_parse", return_value=SimpleNamespace(cudnn_benchmark=True)),
            patch.object(inference, "_run_inference", side_effect=fail_during_inference),
        ):
            with self.assertRaisesRegex(RuntimeError, "test inference failure"):
                inference.main()
            self.assertFalse(torch.backends.cudnn.benchmark)


if __name__ == "__main__":
    unittest.main()
