"""Unit tests for opt-in `strata_evict` GEN key serialization in `StrataEngine.sampling_keys`."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve.server import StrataEngine


class StrataEvictSamplingKeys(unittest.TestCase):
    def test_absent_is_noop(self):
        self.assertEqual(StrataEngine.sampling_keys({}), "")

    def test_serializes_vis_qsa_snap_and_resink(self):
        keys = StrataEngine.sampling_keys({
            "strata_prefix": {"tokens": 4096},
            "strata_evict": {
                "mode": "vis_qsa_snap",
                "keep_vis": 1,
                "keep_ratio": 0.15,
                "window_tokens": 2048,
                "resink": True,
            },
        })
        self.assertEqual(
            keys,
            " pin=4096 evict_mode=2 evict_vis=1 evict_ratio=0.1500 evict_win=2048 resink=1",
        )

    def test_split_engine_omits_strata_evict_keys(self):
        keys = StrataEngine.sampling_keys(
            {"strata_evict": {"mode": "vis_qsa_snap", "resink": True}},
            split=True,
        )
        self.assertEqual(keys, "")

    def test_serializes_window_20k_keep_text_and_numeric_mode(self):
        keys = StrataEngine.sampling_keys({
            "strata_evict": {
                "mode": "vis_snapkv",
                "keep_vis": 0,
                "keep_ratio": 1.0,
                "window_tokens": 20480,
                "resink": False,
            },
        })
        self.assertEqual(
            keys,
            " evict_mode=2 evict_vis=0 evict_ratio=1.0000 evict_win=20480 resink=0",
        )
        keys_num = StrataEngine.sampling_keys({
            "strata_evict": {"mode": 1, "window_tokens": 4096},
        })
        self.assertEqual(keys_num, " evict_mode=1 evict_win=4096")

    def test_ignores_out_of_range_or_bool_values(self):
        keys = StrataEngine.sampling_keys({
            "strata_evict": {
                "mode": True,
                "keep_vis": -1,
                "keep_ratio": 1.5,
                "window_tokens": 16,
                "resink": "yes",
            },
        })
        self.assertEqual(keys, "")

    def test_serializes_canonical_kv_compression_and_prefers_over_legacy(self):
        keys = StrataEngine.sampling_keys({
            "kv_compression": {
                "policy": "visual_priority",
                "keep_recent_images": 1,
                "retain_ratio": 0.15,
                "keep_recent_tokens": 2048,
                "preserve_coherence": True,
            },
            "strata_evict": {
                "mode": "window",
                "window_tokens": 8192,
            },
        })
        self.assertEqual(
            keys,
            " evict_mode=2 evict_vis=1 evict_ratio=0.1500 evict_win=2048 resink=1",
        )
        keys_win = StrataEngine.sampling_keys({
            "kv_compression": {"policy": "sliding_window", "keep_recent_tokens": 4096},
        })
        self.assertEqual(keys_win, " evict_mode=1 evict_win=4096")
        keys_split = StrataEngine.sampling_keys(
            {"kv_compression": {"policy": "visual_priority", "preserve_coherence": True}},
            split=True,
        )
        self.assertEqual(keys_split, "")


if __name__ == "__main__":
    unittest.main()
