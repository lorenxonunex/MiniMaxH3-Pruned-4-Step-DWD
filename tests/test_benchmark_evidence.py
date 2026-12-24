import json
import math
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class BenchmarkEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / "results/benchmarks.jsonl"
        cls.rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    def test_records_are_unique_and_complete(self):
        ids = [row["run_id"] for row in self.rows]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids), 9)
        self.assertTrue(all(row["sampling_steps"] == 4 for row in self.rows))
        self.assertTrue(all(row["model"] == "MiniMax-H3 Pruned 20B INT8 ConvRot" for row in self.rows))

    def test_final_ab_speedups_match_decoder_timings(self):
        expected = {
            "20261223_111031_d5b72e": 13.01,
            "20261223_002551_079984_04_h3_ab_head_only_cal_5s_720p": 9.66,
        }
        by_id = {row["run_id"]: row for row in self.rows}
        for run_id, speedup in expected.items():
            row = by_id[run_id]
            t = row["stage_times"]
            self.assertGreater(t["vae_decode_s"], 0)
            ratio = t["vae_decode_s"] / t["dwd_decode_s"]
            self.assertTrue(math.isclose(ratio, speedup, rel_tol=0.002))
            self.assertAlmostEqual(row["metrics"]["decode_speedup_x"], speedup, places=2)

    def test_dwd_only_records_skip_native_video_vae(self):
        rows = [row for row in self.rows if row["decode_mode"] == "dwd_only"]
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row["stage_times"]["vae_decode_s"] == 0.0 for row in rows))
        self.assertTrue(all(row["stage_times"]["dwd_decode_s"] > 0 for row in rows))

    def test_selected_video_evidence_is_present(self):
        for name in ("ab-compare-480p.mp4", "dwd-only-720p.mp4"):
            path = ROOT / "artifacts" / name
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 100_000)

    def test_model_weights_and_latent_caches_are_not_bundled(self):
        for pattern in ("*.safetensors", "*.pt", "*.pth", "*.gguf"):
            self.assertEqual(list(ROOT.rglob(pattern)), [])


if __name__ == "__main__":
    unittest.main()
