import unittest

import torch
from torch import nn

from vidar_attack.instrumentation import CrossAttentionRecorder, flatten_trace_field
from vidar_attack.offsets import SharedLayerOffsets, trace_field_mapping


class ToyCrossAttention(nn.Module):
    def __init__(self, dim=8, num_heads=2):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)
        self.norm_q = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm_k = nn.LayerNorm(dim, elementwise_affine=False)

    def forward(self, x, context, context_lens=None):
        batch = x.shape[0]
        q = self.norm_q(self.q(x)).view(batch, -1, self.num_heads, self.head_dim)
        k = self.norm_k(self.k(context)).view(batch, -1, self.num_heads, self.head_dim)
        v = self.v(context).view(batch, -1, self.num_heads, self.head_dim)
        logits = torch.einsum("blhd,bshd->bhls", q, k) / self.head_dim**0.5
        attended = torch.einsum("bhls,bshd->blhd", logits.softmax(-1), v)
        return self.o(attended.flatten(2))


class ToyBlock(nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.cross_attn = ToyCrossAttention(dim)

    def forward(self, x, context):
        return x + self.cross_attn(x, context, None)


class ToyModel(nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.blocks = nn.ModuleList([ToyBlock(dim), ToyBlock(dim)])

    def forward(self, x, context):
        for block in self.blocks:
            x = block(x, context)
        return x


class InstrumentationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = ToyModel().double()
        self.x = torch.randn(1, 3, 8, dtype=torch.float64)
        self.context = torch.randn(1, 4, 8, dtype=torch.float64)

    def test_noop_is_bitwise_transparent_and_records_both_sites(self):
        reference = self.model(self.x, self.context)
        with CrossAttentionRecorder(
            self.model, capture_qkv=True, detach=False
        ) as recorder:
            with recorder.session(branch="conditional", noise_id="1234", call_index=0):
                actual = self.model(self.x, self.context)
            self.assertTrue(torch.equal(reference, actual))
            self.assertEqual(len(recorder.records), 2)
            self.assertEqual(recorder.records[0].key.module_name, "blocks.0.cross_attn")
            self.assertIsNotNone(recorder.records[0].q)
            flat = flatten_trace_field(recorder.records)
            self.assertEqual(flat.ndim, 1)
            self.assertGreater(flat.numel(), 0)

    def test_zero_intervention_is_transparent_and_nonzero_changes_output(self):
        reference = self.model(self.x, self.context)
        with CrossAttentionRecorder(self.model) as recorder:
            zero = lambda key, state: torch.zeros(1, 1, state.shape[-1], dtype=state.dtype)
            with recorder.session(
                branch="conditional",
                noise_id="1234",
                call_index=0,
                offset_provider=zero,
            ):
                zero_output = self.model(self.x, self.context)
            self.assertTrue(torch.equal(reference, zero_output))

            nonzero = lambda key, state: torch.full(
                (1, 1, state.shape[-1]), 0.05, dtype=state.dtype
            )
            with recorder.session(
                branch="conditional",
                noise_id="1234",
                call_index=1,
                offset_provider=nonzero,
            ):
                changed = self.model(self.x, self.context)
            self.assertFalse(torch.equal(reference, changed))

    def test_branch_metadata_is_kept_separate(self):
        with CrossAttentionRecorder(self.model) as recorder:
            for branch in ("conditional", "unconditional"):
                with recorder.session(branch=branch, noise_id="n0", call_index=2):
                    self.model(self.x, self.context)
            self.assertEqual(len(recorder.select(branch="conditional")), 2)
            self.assertEqual(len(recorder.select(branch="unconditional")), 2)

    def test_shared_layer_offsets_are_reused_across_branches(self):
        with CrossAttentionRecorder(self.model, detach=False) as recorder:
            with recorder.session(branch="conditional", noise_id="n0", call_index=0):
                self.model(self.x, self.context)
            layout = SharedLayerOffsets.from_records(recorder.records)
            offsets = layout.zeros(dtype=torch.float64)
            offsets[0, 0] = 0.25
            recorder.clear()
            for branch in ("conditional", "unconditional"):
                with recorder.session(
                    branch=branch,
                    noise_id="n0",
                    call_index=0,
                    offset_provider=layout.provider(offsets),
                ):
                    self.model(self.x, self.context)
            self.assertEqual(layout.shape, (2, 8))
            self.assertEqual(len(trace_field_mapping(recorder.records)), 4)
            first_site = [
                record for record in recorder.records
                if record.key.module_name == layout.site_names[0]
            ]
            self.assertEqual(len(first_site), 2)
            for record in first_site:
                delta = record.injected_state - record.original_state
                self.assertTrue(torch.all(delta[..., 0] == 0.25))

    def test_record_discard_mode_keeps_intervention_but_releases_traces(self):
        reference = self.model(self.x, self.context)
        offset = lambda key, state: torch.full(
            (1, 1, state.shape[-1]), 0.05, dtype=state.dtype
        )
        with CrossAttentionRecorder(
            self.model, retain_records=False
        ) as recorder:
            with recorder.session(
                branch="conditional",
                noise_id="n0",
                call_index=0,
                offset_provider=offset,
            ):
                changed = self.model(self.x, self.context)
            self.assertFalse(torch.equal(reference, changed))
            self.assertEqual(recorder.records, [])


if __name__ == "__main__":
    unittest.main()
