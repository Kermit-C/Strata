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


if __name__ == "__main__":
    unittest.main()
