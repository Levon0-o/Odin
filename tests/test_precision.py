import unittest
from unittest.mock import patch

import torch

from odin.precision import resolve_precision_mode


class PrecisionModeTests(unittest.TestCase):
    def test_cpu_uses_fp32_and_preserves_fp16_fallback(self):
        mode = resolve_precision_mode("cpu", fp16_requested=True)
        self.assertEqual(mode.name, "fp32")
        self.assertFalse(mode.mixed_precision)
        self.assertFalse(mode.bfloat16)
        self.assertIsNone(mode.autocast_dtype)
        self.assertFalse(mode.use_grad_scaler)

    def test_cpu_rejects_bfloat16_request(self):
        with self.assertRaisesRegex(ValueError, "requires CUDA"):
            resolve_precision_mode("cpu", bf16_requested=True)

    def test_fp16_uses_float16_autocast_and_gradient_scaling(self):
        mode = resolve_precision_mode("cuda", fp16_requested=True)
        self.assertEqual(mode.name, "fp16")
        self.assertEqual(mode.autocast_dtype, torch.float16)
        self.assertTrue(mode.use_grad_scaler)

    def test_bf16_uses_bfloat16_without_gradient_scaling_when_supported(self):
        with patch("torch.cuda.is_bf16_supported", return_value=True):
            mode = resolve_precision_mode("cuda", bf16_requested=True)
        self.assertEqual(mode.name, "bf16")
        self.assertEqual(mode.autocast_dtype, torch.bfloat16)
        self.assertFalse(mode.use_grad_scaler)
        self.assertTrue(mode.bfloat16)

    def test_bf16_is_rejected_when_device_does_not_support_it(self):
        with patch("torch.cuda.is_bf16_supported", return_value=False):
            with self.assertRaisesRegex(ValueError, "does not report BF16 support"):
                resolve_precision_mode("cuda", bf16_requested=True)

    def test_fp16_and_bf16_are_mutually_exclusive(self):
        with self.assertRaisesRegex(ValueError, "cannot be enabled together"):
            resolve_precision_mode("cuda", fp16_requested=True, bf16_requested=True)

    def test_invalid_precision_flags_and_devices_are_rejected(self):
        with self.assertRaises(TypeError):
            resolve_precision_mode("cpu", bf16_requested=1)
        with self.assertRaises(ValueError):
            resolve_precision_mode("mps")


if __name__ == "__main__":
    unittest.main()
