"""CPU-only regression tests for per-call sparse-grid recall accumulators."""
from pathlib import Path
import unittest


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "src" / "sparsegrid80_tu.cu"
PAIRTRACK = HERE / "src" / "pairtrack.cuh"


def projected_samples(calls, delta, clear_before, check_after):
    value = 0.0
    samples = []
    for _ in range(calls):
        if clear_before:
            value = 0.0
        value += delta
        samples.append(value)
        if check_after:
            value = 0.0
    return samples


class RecallClearTests(unittest.TestCase):
    def test_clear_kernel_resets_only_per_call_buffers(self):
        source = SOURCE.read_text(encoding="utf-8")
        body = source.split("__global__ void recall_clear_k", 1)[1].split("// Runs after recall_k", 1)[0]
        self.assertIn("if (i < nqBlk * 128)", body)
        self.assertIn("d_proj[i] = 0.f;", body)
        self.assertIn("d_sprs[i] = 0.f;", body)
        self.assertNotIn("d_resid", body)
        self.assertNotIn("d_check", body)

    def test_clear_precedes_projected_recall_on_the_same_stream(self):
        source = SOURCE.read_text(encoding="utf-8")
        block = source.split("const bool projOn =", 1)[1].split("recall::arm();", 1)[0]
        clear = block.index("recall::recall_clear_k<<<")
        launch = block.index("recall::recall_k<<<")
        self.assertLess(clear, launch)
        self.assertIn("if (projOn)", block[:clear])
        self.assertIn("nqBlk < recall::MAXQB ? nqBlk : recall::MAXQB", block[:clear])
        self.assertIn(
            "recall::recall_clear_k<<<(clearQb * 128 + 255) / 256, 256, 0, stream>>>(clearQb)",
            block[clear:launch])
        self.assertTrue(block[launch:].startswith(
            "recall::recall_k<<<dim3((unsigned)nqBlk, (unsigned)HEADS), 128, shm, stream>>>"))

    def test_fused_calls_do_not_inherit_projected_sums(self):
        pairtrack = PAIRTRACK.read_text(encoding="utf-8")
        self.assertIn("RECALL_DEST.on && !outFused80", pairtrack)
        source = SOURCE.read_text(encoding="utf-8")
        clear_before = "recall::recall_clear_k<<<" in source
        self.assertEqual(projected_samples(2, 2.5, clear_before, False), [2.5, 2.5])


if __name__ == "__main__":
    unittest.main()
