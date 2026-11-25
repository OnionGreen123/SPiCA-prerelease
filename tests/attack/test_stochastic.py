import types
import unittest

import torch

from vidar_attack.instrumentation import CrossAttentionRecord, TraceKey
from vidar_attack.replay import GradientWanI2VReplay, WanI2VPrepared, WanI2VReplaySpec
from vidar_attack.stochastic import (
    _pooled_shard_sums,
    cpu_bank_loss,
    flow_matching_state,
    freeze_cpu_bank,
    pooled_trace_mapping,
)


class _IdentityModel(torch.nn.Module):
    def forward(self, latent, *, t, context, seq_len):
        return [latent[0] + t.flatten()[0] * 0.0]


class _IdentityCrossAttention(torch.nn.Module):
    def forward(self, x, context, context_lens=None):
        return x


class _OffsetReplayBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cross_attn = _IdentityCrossAttention()


class _OffsetReplayModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([_OffsetReplayBlock()])

    def forward(self, latent, *, t, context, seq_len):
        value = latent[0]
        channels, frames, height, width = value.shape
        tokens = value.permute(1, 2, 3, 0).reshape(1, -1, channels)
        tokens = self.blocks[0].cross_attn(tokens, context[0], None)
        output = tokens.reshape(frames, height, width, channels).permute(3, 0, 1, 2)
        return [output + t.flatten()[0] * 0.0]


class StochasticObjectiveTests(unittest.TestCase):
    def test_flow_matching_state_has_exact_endpoints(self):
        clean = torch.full((2, 3), 2.0)
        noise = torch.full((2, 3), -4.0)
        self.assertTrue(
            torch.equal(
                flow_matching_state(clean, noise, 0, num_train_timesteps=1000),
                clean,
            )
        )
        self.assertTrue(
            torch.equal(
                flow_matching_state(clean, noise, 1000, num_train_timesteps=1000),
                noise,
            )
        )
        middle = flow_matching_state(clean, noise, 250, num_train_timesteps=1000)
        self.assertTrue(torch.allclose(middle, clean * 0.75 + noise * 0.25))

    def test_pooled_trace_preserves_time_tiles_and_gradients(self):
        prepared = WanI2VPrepared(
            clean_pixels=torch.zeros(3, 4, 4),
            context=[torch.zeros(1, 1, 2)],
            context_null=[torch.zeros(1, 1, 2)],
            noise=torch.zeros(1, 2, 4, 4),
            mask2=torch.ones(1, 2, 4, 4),
            seq_len=32,
            output_height=4,
            output_width=4,
        )
        response = torch.arange(32.0).view(1, 32, 1).requires_grad_(True)
        key = TraceKey("conditional", "1234", 3, "blocks.0.cross_attn", 0)
        record = CrossAttentionRecord(
            key=key,
            original_state=response,
            injected_state=response,
            context=torch.zeros(1, 1, 1),
            response=response,
        )
        mapping = pooled_trace_mapping(
            [record], prepared, patch_height=1, patch_width=1
        )
        summary = next(iter(mapping.values()))
        self.assertEqual(tuple(summary.shape), (1, 2, 4, 1))
        summary.sum().backward()
        self.assertIsNotNone(response.grad)
        self.assertTrue(torch.all(response.grad > 0))

    def test_pooled_trace_can_select_post_offset_injected_state(self):
        prepared = WanI2VPrepared(
            clean_pixels=torch.zeros(3, 4, 4),
            context=[torch.zeros(1, 1, 2)],
            context_null=[torch.zeros(1, 1, 2)],
            noise=torch.zeros(1, 2, 4, 4),
            mask2=torch.ones(1, 2, 4, 4),
            seq_len=32,
            output_height=4,
            output_width=4,
        )
        injected = torch.arange(32.0).view(1, 32, 1).requires_grad_(True)
        response = torch.full_like(injected, -99.0)
        record = CrossAttentionRecord(
            key=TraceKey("conditional", "1234", 1, "blocks.0.cross_attn", 0),
            original_state=torch.zeros_like(injected),
            injected_state=injected,
            context=torch.zeros(1, 1, 1),
            response=response,
        )
        mapping = pooled_trace_mapping(
            [record], prepared, patch_height=1, patch_width=1,
            field="injected_state",
        )
        summary = next(iter(mapping.values()))
        self.assertFalse(torch.equal(summary, torch.full_like(summary, -99.0)))
        summary.sum().backward()
        self.assertTrue(torch.all(injected.grad > 0))

    def test_sharded_pooling_matches_native_with_padding_and_gradients(self):
        full = torch.arange(32.0).view(1, 32, 1)
        padded = torch.cat([full, torch.tensor([[[999.0]]])], dim=1)
        shards = [value.detach().clone().requires_grad_(True) for value in padded.chunk(3, dim=1)]
        sums = []
        counts = []
        for rank, shard in enumerate(shards):
            shard_sum, shard_count = _pooled_shard_sums(
                shard,
                global_token_start=rank * shard.shape[1],
                latent_frames=2,
                grid_height=4,
                grid_width=4,
                spatial_rows=2,
                spatial_columns=2,
            )
            sums.append(shard_sum)
            counts.append(shard_count)
        distributed = (sum(sums) / sum(counts).view(1, -1, 1)).reshape(1, 2, 4, 1)

        prepared = WanI2VPrepared(
            clean_pixels=torch.zeros(3, 4, 4),
            context=[torch.zeros(1, 1, 2)],
            context_null=[torch.zeros(1, 1, 2)],
            noise=torch.zeros(1, 2, 4, 4),
            mask2=torch.ones(1, 2, 4, 4),
            seq_len=33,
            output_height=4,
            output_width=4,
        )
        key = TraceKey("conditional", "1234", 3, "blocks.0.cross_attn", 0)
        native = pooled_trace_mapping(
            [CrossAttentionRecord(
                key=key,
                original_state=full,
                injected_state=full,
                context=torch.zeros(1, 1, 1),
                response=full,
            )],
            prepared,
            patch_height=1,
            patch_width=1,
        )
        self.assertTrue(torch.equal(distributed, next(iter(native.values()))))
        distributed.sum().backward()
        self.assertTrue(torch.all(shards[0].grad > 0))
        self.assertTrue(torch.all(shards[1].grad > 0))
        self.assertTrue(torch.all(shards[2].grad[:, :-1] > 0))
        self.assertEqual(float(shards[2].grad[:, -1].abs().max()), 0.0)

    def test_optional_deterministic_no_grad_sum_and_flag_restoration(self):
        from unittest.mock import patch
        value = torch.arange(33.).reshape(1, 33, 1)
        kwargs = dict(global_token_start=0, latent_frames=2, grid_height=4,
                      grid_width=4, spatial_rows=2, spatial_columns=2)
        flags = (torch.are_deterministic_algorithms_enabled(),
                 torch.is_deterministic_algorithms_warn_only_enabled())
        for enabled, warn_only in [(False, False), (True, True), (True, False)]:
            try:
                torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
                with torch.no_grad():
                    original = _pooled_shard_sums(value, **kwargs)
                    actual = _pooled_shard_sums(value, **kwargs, deterministic_no_grad=True)
                    self.assertTrue(all(torch.equal(a, b) for a, b in zip(original, actual)))
                    self.assertEqual((torch.are_deterministic_algorithms_enabled(),
                                      torch.is_deterministic_algorithms_warn_only_enabled()),
                                     (enabled, warn_only))
                    with patch('torch.index_add', side_effect=RuntimeError('test failure')):
                        with self.assertRaises(RuntimeError):
                            _pooled_shard_sums(value, **kwargs, deterministic_no_grad=True)
                    self.assertEqual((torch.are_deterministic_algorithms_enabled(),
                                      torch.is_deterministic_algorithms_warn_only_enabled()),
                                     (enabled, warn_only))
            finally:
                torch.use_deterministic_algorithms(flags[0], warn_only=flags[1])
        with self.assertRaises(RuntimeError):
            _pooled_shard_sums(value, **kwargs, deterministic_no_grad=True)
        with torch.no_grad(), self.assertRaises(RuntimeError):
            _pooled_shard_sums(value.requires_grad_(True), **kwargs, deterministic_no_grad=True)

    def test_cpu_bank_moves_targets_without_breaking_pixel_gradient(self):
        target = {"site": torch.tensor([1.0, 2.0])}
        clean = {"site": torch.tensor([2.0, 2.0])}
        bank = freeze_cpu_bank(target, clean)
        candidate_value = torch.tensor([2.0, 2.0], requires_grad=True)
        loss = cpu_bank_loss({"site": candidate_value}, bank)
        self.assertAlmostEqual(float(loss.detach()), 0.125, places=6)
        loss.backward()
        self.assertIsNotNone(candidate_value.grad)

    def test_single_call_repins_context_without_scheduler_step(self):
        pipeline = types.SimpleNamespace(
            device=torch.device("cpu"),
            param_dtype=torch.float32,
            model=_IdentityModel(),
        )
        replay = GradientWanI2VReplay(
            pipeline,
            WanI2VReplaySpec(
                prompt="source", negative_prompt="", seed=7, frame_num=5,
                sampling_steps=2,
            ),
        )
        replay._scheduler = lambda: types.SimpleNamespace(
            timesteps=torch.tensor([1000.0, 500.0])
        )
        prepared = WanI2VPrepared(
            clean_pixels=torch.zeros(3, 2, 2),
            context=[torch.zeros(1, 1, 2)],
            context_null=[torch.zeros(1, 1, 2)],
            noise=torch.zeros(1, 2, 2, 2),
            mask2=torch.cat(
                [torch.zeros(1, 1, 2, 2), torch.ones(1, 1, 2, 2)], dim=1
            ),
            seq_len=8,
            output_height=2,
            output_width=2,
        )
        encoded = torch.full((1, 1, 2, 2), 3.0, requires_grad=True)
        state = torch.full((1, 2, 2, 2), 9.0)
        result = replay.single_call_encoded(
            encoded, prepared, latent_state=state, timestep_index=1
        )
        self.assertTrue(torch.equal(result.latent_input[:, :1], encoded))
        self.assertTrue(torch.equal(result.latent_input[:, 1:], state[:, 1:]))
        self.assertEqual(result.timestep, 500.0)
        result.prediction.sum().backward()
        self.assertIsNotNone(encoded.grad)

    def test_offset_provider_without_explicit_recorder_changes_and_differentiates(self):
        class Scheduler:
            timesteps = torch.tensor([2.0])

            def step(self, prediction, timestep, latent, **kwargs):
                return (latent - prediction * 0.1,)

        pipeline = types.SimpleNamespace(
            device=torch.device("cpu"),
            param_dtype=torch.float32,
            model=_OffsetReplayModel(),
            vae=types.SimpleNamespace(decode=lambda values: values),
        )
        replay = GradientWanI2VReplay(
            pipeline,
            WanI2VReplaySpec(
                prompt="source", negative_prompt="", seed=7, frame_num=5,
                sampling_steps=1,
            ),
        )
        replay._scheduler = Scheduler
        prepared = WanI2VPrepared(
            clean_pixels=torch.zeros(3, 2, 2),
            context=[torch.zeros(1, 1, 1)],
            context_null=[torch.zeros(1, 1, 1)],
            noise=torch.ones(1, 2, 2, 2),
            mask2=torch.ones(1, 2, 2, 2),
            seq_len=8,
            output_height=2,
            output_width=2,
        )
        encoded = torch.zeros(1, 1, 2, 2)
        offset = torch.tensor([0.25], requires_grad=True)

        def provider(key, state):
            return offset.view(1, 1, 1)

        plain_call = replay.single_call_encoded(
            encoded,
            prepared,
            latent_state=prepared.noise,
            timestep_index=0,
        )
        offset_call = replay.single_call_encoded(
            encoded,
            prepared,
            latent_state=prepared.noise,
            timestep_index=0,
            offset_provider=provider,
        )
        self.assertFalse(torch.equal(plain_call.prediction, offset_call.prediction))
        self.assertEqual(offset_call.records, [])
        offset_call.prediction.sum().backward()
        self.assertIsNotNone(offset.grad)
        self.assertGreater(float(offset.grad.abs()), 0.0)

        plain_rollout = replay.run_encoded(encoded, prepared, decode=False)
        offset_rollout = replay.run_encoded(
            encoded, prepared, offset_provider=provider, decode=False
        )
        self.assertFalse(torch.equal(plain_rollout.latent, offset_rollout.latent))
        self.assertEqual(offset_rollout.records, [])

    def test_replay_can_capture_actual_on_policy_states_and_predictions(self):
        class Scheduler:
            timesteps = torch.tensor([2.0, 1.0])

            def step(self, prediction, timestep, latent, **kwargs):
                return (latent - prediction * 0.1,)

        pipeline = types.SimpleNamespace(
            device=torch.device("cpu"),
            param_dtype=torch.float32,
            model=_IdentityModel(),
            vae=types.SimpleNamespace(decode=lambda values: values),
        )
        replay = GradientWanI2VReplay(
            pipeline,
            WanI2VReplaySpec(
                prompt="source", negative_prompt="", seed=7, frame_num=5,
                sampling_steps=2,
            ),
        )
        replay._scheduler = Scheduler
        prepared = WanI2VPrepared(
            clean_pixels=torch.zeros(3, 2, 2),
            context=[torch.zeros(1, 1, 2)],
            context_null=[torch.zeros(1, 1, 2)],
            noise=torch.ones(1, 2, 2, 2),
            mask2=torch.ones(1, 2, 2, 2),
            seq_len=8,
            output_height=2,
            output_width=2,
        )
        encoded = torch.zeros(1, 1, 2, 2)
        result = replay.run_encoded(
            encoded, prepared, decode=False, capture_steps=True,
        )
        self.assertEqual(len(result.latent_inputs), 2)
        self.assertEqual(len(result.predictions), 2)
        self.assertTrue(torch.equal(result.latent_inputs[0], prepared.noise))
        self.assertFalse(torch.equal(result.latent_inputs[0], result.latent_inputs[1]))
        plain = replay.run_encoded(encoded, prepared, decode=False)
        self.assertIsNone(plain.latent_inputs)
        self.assertIsNone(plain.predictions)


if __name__ == "__main__":
    unittest.main()
