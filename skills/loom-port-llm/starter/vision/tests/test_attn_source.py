"""CPU checks for the vision attention generator's dispatch contract."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gen_vision as G


class AttentionSourceTests(unittest.TestCase):
    def test_inkling_full_attention_tiles_queries_and_uses_mma(self):
        name, source = G.attention(64, 16, 1024, 0, 0, 0, 0.125)
        self.assertEqual(name, "v_attn_64x16_s1024_0_0_0")
        self.assertIn("vector.mma", source)
        self.assertIn("%cQT = index.constant 128 : index", source)
        self.assertIn("%qtiles = index.div %qceil, %cQT : index", source)
        self.assertIn("%cWI = index.constant 256 : index", source)
        self.assertIn("workgroup_size(%cWI, %c1, %c1)", source)
        self.assertIn("%cKT = index.constant 64 : index", source)
        self.assertIn("%key_tiles = index.div %key_ceiling, %cKT : index", source)
        self.assertIn("scf.if %stage", source)
        self.assertRegex(source, r"kernel\.launch\.config workgroups\(%qtiles, %heads, %c1\)")
        self.assertRegex(source, r"launch\(%tokens_arg: index, %gw_arg: index, %q: buffer, %k: buffer, %v: buffer, %o: buffer\)")

    def test_other_shapes_keep_the_wave_kernel(self):
        for args in ((72, 16, 1152, 0, "raster"), (96, 4, 384, 4, "raster")):
            D, NH, S, window, order = args
            with self.subTest(args=args):
                _, source = G.attention(D, NH, S, 0, 0, 0, D ** -0.5, window=window, order=order)
                self.assertNotIn("vector.mma", source)
                self.assertIn("workgroups(%tokens, %heads, %c1)", source)


if __name__ == "__main__":
    unittest.main()
