"""Unit tests for qwen4-mlx-qat auditor, QAT recipe, launcher, and benchmark utils."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
import unittest

from qwen4_mlx_qat.audit import (
    analyze_headers,
    audit_local_dir,
    format_report_markdown,
    round_f32_to_bf16,
    round_f32_to_fp16,
    simulate_fp16_to_bf16_scale_drift,
)
from qwen4_mlx_qat.launch import build_splash_command, select_launch_profile
from qwen4_mlx_qat.qat_recipe import (
    Qwen4TieredQATConfig,
    affine_quantize_group_native_bf16,
    classify_qwen4_module,
    topk_forward_kl_pure_python,
)


def _write_dummy_safetensors(path: Path, header: dict) -> None:
    header_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)


class TestAuditAndDrift(unittest.TestCase):
    def test_bf16_rounding_idempotent(self) -> None:
        for val in (0.0, 1.0, -3.1415926, 0.0023456, 128.75):
            b = round_f32_to_bf16(val)
            self.assertEqual(b, round_f32_to_bf16(b))

    def test_fp16_to_bf16_drift_is_nonzero_while_native_bf16_is_zero(self) -> None:
        sim = simulate_fp16_to_bf16_scale_drift(2048)
        self.assertGreater(sim["fp16_to_bf16_scale_rel_rmse_pct"], 0.1)
        self.assertGreater(sim["fp16_to_bf16_scale_max_rel_err_pct"], 0.3)
        self.assertEqual(sim["native_bf16_cast_drift_pct"], 0.0)
        # Ensure fp16 helper works on edge floats
        self.assertAlmostEqual(round_f32_to_fp16(0.5), 0.5, places=6)

    def test_analyze_headers_detects_clean_native_bf16_and_flags_dirty_quant(self) -> None:
        clean_header = {
            "language_model.model.layers.0.linear_attn.in_proj.weight": {
                "dtype": "U32",
                "shape": [128, 24],
                "data_offsets": [0, 12288],
            },
            "language_model.model.layers.0.linear_attn.in_proj.scales": {
                "dtype": "BF16",
                "shape": [128, 2],
                "data_offsets": [12288, 12800],
            },
            "language_model.model.layers.0.linear_attn.in_proj.biases": {
                "dtype": "BF16",
                "shape": [128, 2],
                "data_offsets": [12800, 13312],
            },
            "vision_tower.patch_embed.weight": {
                "dtype": "BF16",
                "shape": [64, 64],
                "data_offsets": [13312, 21504],
            },
        }
        clean_cfg = {
            "quantization": {
                "bits": 4,
                "group_size": 64,
                "mode": "affine",
                "language_model.model.layers.0.linear_attn.in_proj": {
                    "bits": 6,
                    "group_size": 64,
                    "mode": "affine",
                },
            }
        }
        rep = analyze_headers("synthetic-clean", {"s1.safetensors": clean_header}, clean_cfg)
        self.assertTrue(rep.passes_zero_f16_drift)
        self.assertTrue(rep.passes_zero_3bit_crushing)
        self.assertEqual(rep.f16_scale_bias_count, 0)
        self.assertEqual(rep.bf16_scale_bias_count, 2)
        md = format_report_markdown(rep)
        self.assertIn("PASS (0 F16 scales/biases)", md)

        # Now create a dirty checkpoint with F16 scales + 3-bit crushed expert
        dirty_header = {
            "language_model.model.layers.15.mlp.switch_mlp.down_proj.weight": {
                "dtype": "U32",
                "shape": [128, 12],
                "data_offsets": [0, 6144],
            },
            "language_model.model.layers.15.mlp.switch_mlp.down_proj.scales": {
                "dtype": "F16",
                "shape": [128, 2],
                "data_offsets": [6144, 6656],
            },
        }
        dirty_cfg = {
            "quantization": {
                "bits": 4,
                "group_size": 64,
                "language_model.model.layers.15.mlp.switch_mlp.down_proj": {
                    "bits": 3,
                    "group_size": 64,
                },
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "config.json").write_text(json.dumps(dirty_cfg), encoding="utf-8")
            _write_dummy_safetensors(p / "model.safetensors", dirty_header)
            dirty_rep = audit_local_dir(p)
            self.assertFalse(dirty_rep.passes_zero_f16_drift)
            self.assertFalse(dirty_rep.passes_zero_3bit_crushing)
            self.assertEqual(dirty_rep.f16_scale_bias_count, 1)
            self.assertEqual(dirty_rep.three_bit_module_count, 1)


class TestQATRecipe(unittest.TestCase):
    def test_tiered_module_classification(self) -> None:
        cfg = Qwen4TieredQATConfig()
        p_dense = classify_qwen4_module("language_model.model.layers.17.linear_attn.in_proj_z", cfg)
        self.assertEqual(p_dense.tier, "tier1_dense_6bit_kl_qat")
        self.assertEqual(p_dense.bits, 6)
        self.assertEqual(p_dense.lora_rank, 32)

        p_sens_moe = classify_qwen4_module("language_model.model.layers.10.mlp.switch_mlp.gate_proj", cfg)
        self.assertEqual(p_sens_moe.tier, "tier2_sensitive_moe_6bit")
        self.assertEqual(p_sens_moe.bits, 6)

        p_base_moe = classify_qwen4_module("language_model.model.layers.25.mlp.switch_mlp.gate_proj", cfg)
        self.assertEqual(p_base_moe.tier, "base_moe_4bit")
        self.assertEqual(p_base_moe.bits, 4)
        self.assertFalse(p_base_moe.trainable)

        p_head = classify_qwen4_module("language_model.lm_head", cfg)
        self.assertEqual(p_head.bits, 8)
        self.assertEqual(p_head.lora_rank, 0)

        p_ple = classify_qwen4_module(
            "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0", cfg
        )
        self.assertEqual(p_ple.tier, "frozen_ple_ssd")
        self.assertEqual(p_ple.group_size, 32)

        p_vis = classify_qwen4_module("vision_tower.blocks.0.attn.qkv", cfg)
        self.assertEqual(p_vis.tier, "frozen_vision_bf16")
        self.assertEqual(p_vis.bits, 16)

    def test_native_bf16_affine_quantizer_has_zero_bf16_cast_drift(self) -> None:
        weights = [-0.5 + i * (1.0 / 63.0) for i in range(64)]
        quants, scale_bf16, bias_bf16, dequant = affine_quantize_group_native_bf16(weights, bits=6)
        self.assertEqual(len(quants), 64)
        self.assertEqual(scale_bf16, round_f32_to_bf16(scale_bf16))
        self.assertEqual(bias_bf16, round_f32_to_bf16(bias_bf16))
        max_err = max(abs(w - d) for w, d in zip(weights, dequant))
        self.assertLess(max_err, 0.02)

    def test_topk_forward_kl(self) -> None:
        teacher = [5.0, 2.0, 1.0, -1.0, -3.0]
        kl_same, agree_same = topk_forward_kl_pure_python(teacher, teacher, k=4)
        self.assertAlmostEqual(kl_same, 0.0, places=9)
        self.assertTrue(agree_same)

        student_shifted = [4.5, 2.2, 0.9, -1.0, -3.0]
        kl_diff, agree_diff = topk_forward_kl_pure_python(teacher, student_shifted, k=4)
        self.assertGreater(kl_diff, 0.0)
        self.assertTrue(agree_diff)


class TestLauncher(unittest.TestCase):
    def test_ram_tier_selection(self) -> None:
        p24 = select_launch_profile(24)
        self.assertFalse(p24.supported)

        p32 = select_launch_profile(32)
        self.assertTrue(p32.supported)
        self.assertEqual(p32.kv_format, "q8")
        self.assertEqual(p32.max_context, "256K")

        p48 = select_launch_profile(48)
        self.assertTrue(p48.supported)
        self.assertEqual(p48.kv_format, "bf16")
        self.assertEqual(p48.max_context, "1M")

        cmd = build_splash_command(p48)
        self.assertIn("--kv-format", cmd)
        self.assertIn("bf16", cmd)
        self.assertIn("--draft-model", cmd)


if __name__ == "__main__":
    unittest.main()
