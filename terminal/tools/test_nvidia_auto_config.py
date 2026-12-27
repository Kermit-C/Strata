#!/usr/bin/env python3
"""Unit tests for terminal/tools/nvidia_auto_config.py (runs without a GPU)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import nvidia_auto_config as nac


class NvidiaAutoConfigTest(unittest.TestCase):
    def test_vram_tiers_and_sm_summaries(self):
        # RTX 5090 32 GB headless
        g5090 = nac.GpuInfo("RTX 5090", 32607, 12, 0, desktop_active=False, ram_gib=60.0)
        p5090 = nac.plan_for_gpu(g5090, cudart_major=13)
        self.assertEqual(p5090.primary_model, "UD-Q4_K_XL")
        self.assertTrue(p5090.vision_gpu)
        self.assertEqual(p5090.vram_reserve_mib, 256)
        self.assertEqual(p5090.parallel, 2)
        self.assertEqual(p5090.spec, 3)
        self.assertTrue(any("PF_MXFP8 +" in s for s in p5090.auto_opt_summary))

        # RTX 5060 Ti 16 GB desktop
        g5060ti = nac.GpuInfo("RTX 5060 Ti", 16300, 12, 0, desktop_active=True, ram_gib=64.0)
        p5060ti = nac.plan_for_gpu(g5060ti, cudart_major=13)
        self.assertEqual(p5060ti.primary_model, "UD-IQ4_XS")
        self.assertEqual(p5060ti.vram_reserve_mib, 512)
        self.assertTrue(any("native_i8" in s for s in p5060ti.auto_opt_summary))

        # RTX 4090 24 GB headless (speed vs quality)
        g4090 = nac.GpuInfo("RTX 4090", 24564, 8, 9, desktop_active=False, ram_gib=64.0)
        p4090_fast = nac.plan_for_gpu(g4090, prefer_quality=False)
        p4090_qual = nac.plan_for_gpu(g4090, prefer_quality=True)
        self.assertEqual(p4090_fast.primary_model, "UD-IQ4_XS")
        self.assertEqual(p4090_qual.primary_model, "UD-Q4_K_M")
        self.assertEqual(p4090_fast.spec, 4)

        # RTX 4060 Ti 16 GB desktop
        g4060ti = nac.GpuInfo("RTX 4060 Ti", 16380, 8, 9, desktop_active=True, ram_gib=62.0)
        p4060ti = nac.plan_for_gpu(g4060ti)
        self.assertEqual(p4060ti.primary_model, "UD-IQ4_XS")
        self.assertTrue(p4060ti.vision_gpu)
        self.assertEqual(p4060ti.vram_reserve_mib, 512)
        self.assertIsNone(p4060ti.ram_warning)

        # RTX 4060 8 GB desktop -> CPU Vision + RAM warning when 32 GiB
        g4060 = nac.GpuInfo("RTX 4060", 8188, 8, 9, desktop_active=True, ram_gib=32.0)
        p4060 = nac.plan_for_gpu(g4060)
        self.assertEqual(p4060.primary_model, "GSQ-RCO-IQ2_S")
        self.assertFalse(p4060.vision_gpu)
        self.assertIsNotNone(p4060.ram_warning)

        # A100 80 GB datacenter -> FP32-acc ViT, no KQP_CUDA
        ga100 = nac.GpuInfo("A100-80GB", 81920, 8, 0, desktop_active=False, ram_gib=256.0)
        pa100 = nac.plan_for_gpu(ga100)
        self.assertEqual(pa100.primary_model, "UD-Q4_K_XL")
        self.assertTrue(any("FP32-acc" in s for s in pa100.auto_opt_summary))

    def test_build_config_omits_manual_perf_envs(self):
        g = nac.GpuInfo("RTX 4060 Ti", 16380, 8, 9, desktop_active=True, ram_gib=62.0)
        p = nac.plan_for_gpu(g)
        cfg = nac.build_strata_config(
            p,
            engine="/opt/strata",
            model_dir="/models/qwen4",
            trunk_gguf="/models/qwen4/trunk40.gguf",
            pack_dir="/models/qwen4/pack",
            ple_gguf="/models/qwen4/ple.gguf",
            tokenizer_dir="/models/qwen4/tok",
            mtp_dir="/models/qwen4/mtp-rt",
            vision_exe="/opt/strata-vision",
            mmproj_gguf="/models/qwen4/mmproj-BF16.gguf",
        )
        # No manual performance tuning env vars required
        for k in (
            "STRATA_VISION_FAST",
            "STRATA_VIT_GEMM_F16ACC",
            "STRATA_PF_DENSE_MODE",
            "STRATA_PLE_MT",
            "STRATA_PARK_FAST_SYNC",
            "STRATA_KV_GROW_FREE_FIRST",
            "STRATA_MMQ_TIER_SORT",
            "STRATA_REFILL_ASYNC",
            "STRATA_SOLO_MERGE_FIRST",
            "STRATA_KQP_CUDA",
        ):
            self.assertNotIn(k, cfg["env"])
        self.assertEqual(cfg["vision"]["gpu"], True)
        self.assertIn("--native", cfg["args"])
        self.assertIn("--mtp", cfg["args"])
        self.assertIn("512", cfg["args"])

    def test_cli_write_config(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "cfg.json"
            rc = nac.main([
                "--vram-gib", "16", "--sm", "8.9", "--desktop", "--ram-gib", "64",
                "--write-config", str(out), "--json",
            ])
            self.assertEqual(rc, 0)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["model_name"], "Qwen4-35B-A3B-UD-IQ4_XS")


if __name__ == "__main__":
    unittest.main()
