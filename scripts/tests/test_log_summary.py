"""Synthetic game-log tests for log_summary. Run from the checkout with unittest."""

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import log_summary

LOG = """\
\x1b[2m2026-12-16T07:27:17.000000Z\x1b[0m INFO vodka: vodka build version="0.7.6"
console        Xbox Series X
settings       C:\\data\\settings.ini: 3 of 121 options set: upscaler=dlss, upscaler_mode=performance, frame_generation=2x; fixed by the environment: resolution=2560x1440 (LARP_RESOLUTION)
2026-12-16T07:27:25.000000Z  INFO larp_gpu::pager: streamed memory: the native total pool stays 5000 MB; category target 2396 MB (auto for this card's memory)
2026-12-16T07:27:26.000000Z  INFO larp_gpu::mip_bias: LARP_MIP_BIAS: auto-soft, log2(render/display) with upscaler on, else 0; offset now -1.000 (render/display 0.500)
2026-12-16T07:27:30.000000Z  INFO larp_gpu::host: 30.0 fps, 33.3 ms/frame (0.2 ms preparing: copies 0.0 ms 0.0 MB; 0.0 ms on the GPU; 0.0 ms copying back 0.0 MB), 11 draws/frame; dropped
2026-12-16T07:27:31.000000Z  WARN larp_gpu::host: hitch: frame interval exceeded threshold dt_ms=400.0
2026-12-16T07:27:32.000000Z  INFO larp_gpu::dlss: DLSS: feature made render=1280x720 output=2560x1440 perf_quality=0 preset="K" flags=0x4b
2026-12-16T07:27:40.000000Z  INFO larp_gpu::host: 24.0 fps, 41.7 ms/frame (9.0 ms preparing: copies 0.1 ms 1.0 MB; 1.0 ms on the GPU; 0.1 ms copying back 0.0 MB), 9000 draws/frame; dropped
2026-12-16T07:27:41.000000Z  INFO larp_gpu::host: times between presents over 120 frames: shortest 30.0 ms, median 42.0, 95th percentile 50.0, 99th 60.0, longest 70.0; change
2026-12-16T07:27:42.000000Z  WARN larp_gpu::host: hitch: frame interval exceeded threshold dt_ms=80.0
2026-12-16T07:27:43.000000Z  INFO larp_gpu::cardmem: card memory summary pools=Textures 900 ram_mb=11000 committed_mb=19000 card_mb=6500 budget_mb=7000 over_target_samples=10 level=0 pipelines=100
2026-12-16T07:27:44.000000Z  INFO larp_gpu::cardmem: streaming pressure: far streamed textures thinned to level 2 of 4 (0: as the title chooses)
2026-12-16T07:28:10.000000Z  INFO larp_gpu::host: 22.0 fps, 45.5 ms/frame (10.0 ms preparing: copies 0.1 ms 1.0 MB; 3.0 ms on the GPU; 0.1 ms copying back 0.0 MB), 7000 draws/frame; dropped
2026-12-16T07:28:11.000000Z  INFO larp_gpu::cardmem: card memory summary pools=Textures 950 ram_mb=11500 committed_mb=19200 card_mb=6900 budget_mb=6800 over_target_samples=900 level=2 pipelines=120
"""


class LogSummaryTest(unittest.TestCase):
    def summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.log"
            path.write_text(LOG, encoding="utf-8")
            return log_summary.parse(path)

    def test_header(self):
        s = self.summary()
        self.assertEqual(s.console, "Xbox Series X")
        self.assertEqual(s.settings["upscaler_mode"], "performance")
        self.assertEqual(s.settings["resolution"], "2560x1440")
        self.assertEqual((s.render, s.output, s.preset), ("1280x720", "2560x1440", "K"))
        self.assertEqual(s.mip_bias, "auto-soft (-1.000)")
        self.assertEqual((s.native_pool_mb, s.category_target_mb), (5000, 2396))

    def test_world_excludes_loading(self):
        s = self.summary()
        self.assertEqual(s.fps, [24.0, 22.0])
        self.assertEqual(s.draws, [9000, 7000])
        self.assertEqual(s.world_seconds, 30.0)
        self.assertEqual(s.hitches, 1)
        self.assertEqual(s.medians, [42.0])

    def test_memory_rows(self):
        r = log_summary.rows(self.summary())
        self.assertEqual(r["VRAM peak / min budget MB"], "6900 / 6800")
        self.assertEqual(r["over-target samples (of 900)"], "900 max")
        self.assertEqual(r["pressure max level"], "2")
        self.assertEqual(r["card_mb trend"], "6500 -> 6900 (max 6900)")


if __name__ == "__main__":
    unittest.main()
