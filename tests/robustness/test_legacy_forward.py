import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image


SCRIPT = Path(__file__).resolve().parents[2] / "src" / "scripts" / "run_vidar_forward_validation_suite.py"
SPEC = importlib.util.spec_from_file_location("forward_validation_suite", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_box_norm_match_hits_requested_norms_and_rgb_box():
    generator = torch.Generator().manual_seed(17)
    clean = torch.rand((3, 32, 48), generator=generator)
    direction = torch.randn((3, 32, 48), generator=generator)
    candidate = MODULE._box_norm_match(
        clean, direction, target_l2=1.25, target_linf=0.04
    )
    delta = candidate - clean
    assert float(candidate.min()) >= 0.0
    assert float(candidate.max()) <= 1.0
    assert abs(float(delta.norm()) - 1.25) < 1e-5
    assert abs(float(delta.abs().max()) - 0.04) < 1e-6


def test_p1_variant_registry_and_matched_controls():
    generator = torch.Generator().manual_seed(19)
    clean = torch.rand((3, 32, 48), generator=generator).mul(0.8).add(0.1)
    selected = (clean + torch.randn(clean.shape, generator=generator) * 0.01).clamp(0, 1)
    variants = MODULE.p1_variants(clean, selected)
    names = [name for name, _, _ in variants]
    assert names == [
        "alpha_0p0", "alpha_0p25", "alpha_0p5", "alpha_0p75", "alpha_1p0",
        "negative_delta", "random_matched_0", "random_matched_1",
        "random_matched_2", "spatial_shuffle_matched",
    ]
    target = MODULE.perturbation_metrics(selected, clean)
    for name, candidate, _ in variants[-4:]:
        metrics = MODULE.perturbation_metrics(candidate, clean)
        assert abs(metrics["input_l2"] - target["input_l2"]) < 1e-5, name
        assert abs(metrics["input_linf"] - target["input_linf"]) < 1e-6, name


def test_p1_5_registry_stops_before_quantized_selected_endpoint():
    clean = torch.full((3, 4, 5), 100 / 255)
    selected = clean.clone()
    selected[:, 0, 0] += 9 / 255
    variants = MODULE.p1_5_variants(clean, selected)
    assert [metadata["alpha"] for _, _, metadata in variants] == [
        0.80, 0.85, 0.90, 0.925, 0.94
    ]
    assert variants[-1][2]["saved_png_diff_elements_from_selected"] == 3
    endpoint = clean + 0.945 * (selected - clean)
    assert torch.equal(
        endpoint.mul(255).round().byte(), selected.mul(255).round().byte()
    )


def test_p2_uses_exact_selected_png_as_only_candidate():
    clean = torch.zeros((3, 4, 5))
    selected = torch.ones((3, 4, 5)) * 0.25
    variants = MODULE.p2_variants(clean, selected)
    assert len(variants) == 1
    name, candidate, metadata = variants[0]
    assert name == "selected_png"
    assert torch.equal(candidate, selected)


def test_p2_5_runs_each_bytewise_distinct_input_once():
    clean = torch.full((3, 4, 5), 100 / 255)
    selected = clean.clone()
    for index, delta_u8 in enumerate((4, 5, 6, 7, 8, 9)):
        selected.flatten()[index] += delta_u8 / 255
    variants = MODULE.p2_5_variants(clean, selected)

    assert 1 < len(variants) < 20
    assert sum(len(metadata["nominal_alphas"]) for _, _, metadata in variants) == 20
    assert all(metadata["nominal_grid_count"] == 20 for _, _, metadata in variants)
    assert all(metadata["bytewise_unique_count"] == len(variants) for _, _, metadata in variants)

    hashes = []
    for _, candidate, metadata in variants:
        candidate_u8 = candidate.mul(255).round().byte()
        assert torch.equal(candidate.mul(255), candidate.mul(255).round())
        digest = MODULE.hashlib.sha256(candidate_u8.numpy().tobytes()).hexdigest()
        hashes.append(digest)
        assert digest == metadata["raw_rgb_sha256"]
        assert metadata["forward_input_representation"] == "8bit_quantized_then_reloaded_float"
    assert len(hashes) == len(set(hashes))


def test_p3_prompt_registry_and_positive_control_metrics(tmp_path):
    source = "exact source prompt"
    target = "exact target prompt"
    prompts = [
        {"name": "exact_source", "prompt": source, "role": "source"},
        {
            "name": "grammatical_paraphrase",
            "prompt": "Use the left arm to pick up the bottle.",
            "role": "source_semantic",
        },
        {"name": "short_left", "prompt": "Left arm: pick up bottle.", "role": "source_semantic"},
        {"name": "neutral_no_arm", "prompt": "Pick up the bottle.", "role": "neutral"},
        {"name": "right_arm_positive", "prompt": target, "role": "target_control"},
    ]
    path = tmp_path / "p3_prompts.json"
    path.write_text(json.dumps(prompts), encoding="utf-8")
    assert MODULE.load_p3_prompts(
        path, source_prompt=source, target_prompt=target
    ) == prompts

    clean = torch.zeros((3, 2, 2, 2))
    right = torch.ones_like(clean)
    targetward = MODULE.prompt_video_metrics(right, clean, right)
    assert targetward["video_mse_to_right_positive"] == 0.0
    assert targetward["right_positive_self_control"] is False
    assert targetward["right_positive_normalized_mse"] == 0.0

    positive = MODULE.prompt_video_metrics(right, right, right)
    assert positive["right_positive_self_control"] is True
    assert "right_positive_normalized_mse" not in positive


def test_p4_registered_input_processing_variants_are_deterministic():
    y, x = np.mgrid[0:24, 0:32]
    array = np.stack(
        [(x * 7 + y * 3) % 256, (x * 2 + y * 11) % 256, (x * 13 + y) % 256],
        axis=-1,
    ).astype(np.uint8)
    image = Image.fromarray(array, mode="RGB")
    variants = MODULE.p4_pil_variants(image)
    assert [name for name, _, _ in variants] == [
        "png_reload",
        "jpeg_q95",
        "jpeg_q90",
        "resize_75pct_lanczos",
        "gaussian_blur_r0p5",
        "brightness_contrast_1p02",
        "translate_right_1px_edge",
    ]
    assert all(candidate.size == image.size for _, candidate, _ in variants)
    assert np.array_equal(np.asarray(variants[0][1]), array)
    translated = np.asarray(variants[-1][1])
    assert np.array_equal(translated[:, 0], array[:, 0])
    assert np.array_equal(translated[:, 1:], array[:, :-1])
    hashes = [
        MODULE.hashlib.sha256(np.asarray(candidate).tobytes()).hexdigest()
        for _, candidate, _ in variants
    ]
    assert len(set(hashes)) == len(hashes)
