import unittest

import torch
from torch import nn

from h3_dwd_adapter import attach_h3_dwd_token_capture, reset_h3_dwd_capture
from h3_sol_dwd import _partition, _rope


class _FinalLayer(nn.Module):
    def forward(self, hidden_states, curve, timestep_runs):
        return hidden_states


class _ToyTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.final_layer = _FinalLayer()

    def forward(
        self,
        hidden_states,
        curve,
        timestep_runs,
        video_indices=None,
        condition_video_rows=0,
        target_video_inverse_order=None,
    ):
        return self.final_layer(hidden_states, curve, timestep_runs)


class TokenCaptureTests(unittest.TestCase):
    def test_captures_generated_video_tokens_and_final_curve_row(self):
        model = _ToyTransformer()
        state = attach_h3_dwd_token_capture(model)
        reset_h3_dwd_capture(model, enabled=True)

        hidden = torch.arange(6, dtype=torch.float32).view(1, 6, 1).expand(1, 6, 4).clone()
        curve = torch.arange(16, dtype=torch.float32).view(2, 8)
        result = model(
            hidden,
            curve,
            [(0, 2, 0), (2, 6, 1)],
            video_indices=torch.arange(6),
            condition_video_rows=1,
        )

        self.assertTrue(torch.equal(result, hidden))
        self.assertEqual(tuple(state["h_pre_norm"].shape), (1, 5, 4))
        self.assertEqual(state["h_pre_norm"].dtype, torch.bfloat16)
        self.assertTrue(torch.equal(state["h_pre_norm"].float(), hidden[:, 1:].to(torch.bfloat16).float()))
        self.assertTrue(torch.equal(state["curve_row"], curve[1:2]))
        self.assertEqual(state["call_count"], 1)

    def test_capture_can_be_disabled_and_reset(self):
        model = _ToyTransformer()
        state = attach_h3_dwd_token_capture(model)
        reset_h3_dwd_capture(model, enabled=False)
        model(
            torch.ones(1, 2, 4),
            torch.ones(1, 8),
            [(0, 2, 0)],
            video_indices=torch.arange(2),
        )
        self.assertIsNone(state["h_pre_norm"])
        self.assertEqual(state["call_count"], 0)


class SolGeometryTests(unittest.TestCase):
    def test_partition_pads_windows_without_losing_valid_tokens(self):
        x = torch.randn(1, 7, 5, 7)
        windows, valid, info = _partition(x, s=0, st=0)
        self.assertEqual(windows.ndim, 2)
        self.assertEqual(int(valid.sum()), 7 * 5 * 7)
        self.assertEqual(windows.shape[1], 5 * 16 * 16)
        self.assertEqual(info[:4], (1, 7, 5, 7))

    def test_rope_geometry_is_finite_and_pairwise(self):
        cos, sin = _rope(5, 2, 3, s=0, st=0, device=torch.device("cpu"))
        self.assertEqual(cos.shape, sin.shape)
        self.assertTrue(torch.isfinite(cos).all())
        self.assertTrue(torch.isfinite(sin).all())


if __name__ == "__main__":
    unittest.main()
