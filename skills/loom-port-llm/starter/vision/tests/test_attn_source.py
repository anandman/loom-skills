"""CPU checks for the vision attention generator's dispatch contract."""

import sys
import unittest
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gen_vision as G
import encoder as E
import gen_component as C


class AttentionSourceTests(unittest.TestCase):
    def test_inkling_full_attention_tiles_queries_and_uses_mma(self):
        name, source = G.attention(64, 16, 1024, 0, 0, 0, 0.125, packed_kv=True)
        self.assertEqual(name, "v_attn_64x16_s1024_0_0_0_kv16")
        self.assertIn("vector.mma", source)
        self.assertIn("%cQT = index.constant 64 : index", source)
        self.assertIn("%qtiles = index.div %qceil, %cQT : index", source)
        self.assertIn("%cWI = index.constant 128 : index", source)
        self.assertIn("workgroup_size(%cWI, %c1, %c1)", source)
        self.assertIn("%cKT = index.constant 64 : index", source)
        self.assertIn("%key_tiles = index.div %key_ceiling, %cKT : index", source)
        self.assertIn("scf.if %stage", source)
        self.assertIn("%kv = buffer.view %k[%zero] : buffer -> view<[%tokens]x1024xf16>", source)
        self.assertIn("%vv = buffer.view %v[%zero] : buffer -> view<[%tokens]x1024xf16>", source)
        self.assertRegex(source, r"kernel\.launch\.config workgroups\(%qtiles, %heads, %c1\)")
        self.assertRegex(source, r"launch\(%tokens_arg: index, %gw_arg: index, %q: buffer, %k: buffer, %v: buffer, %o: buffer\)")

    def test_kv_pack_converts_once_from_f32_to_f16(self):
        name, source = G.attention_pack_kv_f16()
        self.assertEqual(name, "v_attn_pack_kv_f16_1024")
        self.assertIn("view<[%tokens]x1024xf32>", source)
        self.assertIn("view<[%tokens]x1024xf16>", source)
        self.assertIn("%kh = vector.fptrunc %kf", source)

    def test_unpacked_target_shape_keeps_f32_wave_kernel(self):
        name, source = G.attention(64, 16, 1024, 0, 0, 0, 0.125)
        self.assertEqual(name, "v_attn_64x16_s1024_0_0_0")
        self.assertIn("view<[%tokens]x1024xf32>", source)
        self.assertNotIn("vector.mma", source)

    def test_encoder_packs_final_kv_before_attention(self):
        base = "v.blk.0."
        names = ["v.patch_embd.weight", "v.position_embd.weight", "mm.input_projection.weight"]
        names += [base + n + ".weight" for n in (
            "ln1", "attn_q", "attn_k", "attn_v", "attn_q_norm", "attn_k_norm",
            "attn_out", "attn_post_norm", "ln2", "ffn_gate", "ffn_up", "ffn_down", "ffn_post_norm")]
        config = dict(family="gemma4v", E=1024, NH=16, D=64, ffn=4096,
                      patch=14, eps=1e-6, out=2048, out_row=2048, layers=1,
                      merge=3, pos_n=64, mean=[0.5] * 3, std=[0.5] * 3,
                      deepstack=[], tensors={n: dict(type="F16", shape=[1024, 1024], bytes=2 * 1024 * 1024) for n in names})
        plan = E.build(config)
        attn_ops = [(name, [arg[1] for arg in args if arg[0] == "B"])
                    for name, _, args in plan.ops if "attn_pack" in name or name.startswith("v_attn_")]
        self.assertEqual(attn_ops, [
            ("v_attn_pack_kv_f16_1024", ["k", "v", "k16", "v16"]),
            ("v_attn_64x16_s1024_0_0_0_kv16", ["q", "k16", "v16", "o"]),
        ])
        self.assertEqual(E.buffer_exprs(config)["k16"], ("Tp", 1024, 2))
        self.assertEqual(E.buffer_exprs(config)["v16"], ("Tp", 1024, 2))
        self.assertEqual(len(plan.rdna4_fallbacks), 1)
        start, (end, fallback) = next(iter(plan.rdna4_fallbacks.items()))
        self.assertEqual([op[0] for op in plan.ops[start:end]],
                         ["v_attn_pack_kv_f16_1024", "v_attn_64x16_s1024_0_0_0_kv16"])
        self.assertEqual(fallback[0], "v_attn_64x16_s1024_0_0_0")
        self.assertEqual([arg[1] for arg in fallback[2] if arg[0] == "B"], ["q", "k", "v", "o"])
        with patch.dict("os.environ", {"LOOM_RDNA4": "1"}):
            program = C.encoder_program(config)
        self.assertIn('kernel.def target(@rdna3) export("v_attn_64x16_s1024_0_0_0_kv16")', program)
        self.assertIn('// dual-group: rdna4 kernel.launch @v_attn_64x16_s1024_0_0_0[', program)
        self.assertIn('// dual-group: end', program)
        with patch.dict("os.environ", {"LOOM_RDNA4": "0"}):
            single_target = C.encoder_program(config)
        self.assertNotIn('// dual-group:', single_target)
        self.assertNotIn('target(@rdna3) export("v_attn_64x16_s1024_0_0_0_kv16")', single_target)

    def test_other_shapes_keep_the_wave_kernel(self):
        for args in ((72, 16, 1152, 0, "raster"), (96, 4, 384, 4, "raster")):
            D, NH, S, window, order = args
            with self.subTest(args=args):
                _, source = G.attention(D, NH, S, 0, 0, 0, D ** -0.5, window=window, order=order)
                self.assertNotIn("vector.mma", source)
                self.assertIn("workgroups(%tokens, %heads, %c1)", source)


if __name__ == "__main__":
    unittest.main()
