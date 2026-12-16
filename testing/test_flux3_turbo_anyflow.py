"""Tests for FLUX.3 klein turbo AnyFlow 2.0 LoRA (4-step / continuous generation)."""

import os
import sys
from unittest.mock import MagicMock

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from extensions_built_in.diffusion_models.flux3.src.checkpoints import (
    TURBO_FILENAME,
    TURBO_REPO,
)
from extensions_built_in.diffusion_models.flux3.src.transformer import (
    Flux3Transformer,
    Flux3TransformerParams,
    LastLayer,
)
from extensions_built_in.diffusion_models.flux3.src.turbo_anyflow import (
    AnyFlow2CurvatureHead,
    AnyFlow2LastLayer,
    DEFAULT_NUM_HORIZON_BASIS,
    DEFAULT_SHIFT,
    Flux3TurboAnyFlow,
    _swap_halves,
    build_anyflow_sigmas,
    curvature_coefficients,
    map_diffusers_key_to_bfl,
)
from toolkit.models.v2.resolver import resolve_component_file


def test_anyflow_sigmas_and_curvature_coefficients():
    sigmas_4 = build_anyflow_sigmas(4, shift=DEFAULT_SHIFT)
    assert len(sigmas_4) == 5
    assert sigmas_4[0] == 1.0
    assert sigmas_4[-1] == 0.0
    assert all(a > b for a, b in zip(sigmas_4[:-1], sigmas_4[1:]))

    sigmas_8 = build_anyflow_sigmas(8, shift=DEFAULT_SHIFT)
    assert len(sigmas_8) == 9
    assert sigmas_8[0] == 1.0
    assert sigmas_8[-1] == 0.0

    grid = torch.tensor(sigmas_4, dtype=torch.float64)
    coeffs = curvature_coefficients(
        grid[:-1], grid[1:], num_horizon_basis=DEFAULT_NUM_HORIZON_BASIS, shift=DEFAULT_SHIFT
    )
    assert coeffs.shape == (4, DEFAULT_NUM_HORIZON_BASIS)
    assert torch.all(coeffs >= 0.0)
    assert torch.allclose(coeffs.sum(dim=-1), torch.ones(4), atol=1e-5)

    # Ascending query times must raise ValueError
    threw = False
    try:
        curvature_coefficients(torch.tensor([0.2]), torch.tensor([0.8]))
    except ValueError:
        threw = True
    assert threw, "Ascending interval should have raised ValueError"


def test_key_mapping_and_last_layer_equivalence():
    assert map_diffusers_key_to_bfl("norm_out.linear") == (
        "final_layer.image.adaLN_modulation.1",
        True,
    )
    assert map_diffusers_key_to_bfl("proj_out.basis_proj") == (
        "final_layer.image.linear",
        False,
    )
    assert map_diffusers_key_to_bfl("x_embedders.image") == ("emb_in.image", False)
    assert map_diffusers_key_to_bfl("early_stream_modulations.image.linear") == (
        "early_stream_modulations.image.lin",
        False,
    )
    assert map_diffusers_key_to_bfl("mode_blocks.image.2.attn.to_out.0") == (
        "content_mode_blocks.image.2.attn_out",
        False,
    )
    assert map_diffusers_key_to_bfl("single_transformer_blocks.5.ff.linear_in") == (
        "single_blocks.5.mlp_in",
        False,
    )

    # Numerical equivalence between Diffusers (Flux3AdaLayerNorm + Anyflow2CurvatureHead)
    # and BFL (AnyFlow2LastLayer + AnyFlow2CurvatureHead)
    torch.manual_seed(0)
    hidden, out_ch, rank, basis = 64, 16, 8, 128
    last = LastLayer(hidden, out_ch).to(torch.float32)
    nn.init.normal_(last.linear.weight, std=0.1)
    nn.init.normal_(last.adaLN_modulation[1].weight, std=0.1)

    adaln_a = torch.randn(rank, hidden) * 0.05
    adaln_b_diffusers = torch.randn(2 * hidden, rank) * 0.05  # [scale, shift]
    head_a = torch.randn(rank, hidden) * 0.05
    head_b = torch.randn(basis * out_ch, rank) * 0.05

    sigmas = torch.tensor(build_anyflow_sigmas(4), dtype=torch.float64)
    coeffs = curvature_coefficients(sigmas[:-1], sigmas[1:], num_horizon_basis=basis)
    fused_b = torch.einsum("qk,kor->qor", coeffs, head_b.view(basis, out_ch, rank))

    head = AnyFlow2CurvatureHead(
        last.linear, head_a, fused_b, coeff_sums=coeffs.sum(dim=-1), starts=sigmas[:-1].float()
    )
    wrapped = AnyFlow2LastLayer(
        last,
        head=head,
        adaln_lora_a=adaln_a,
        adaln_lora_b=_swap_halves(adaln_b_diffusers),
        adaln_scale=1.0,
    )

    x = torch.randn(2, 5, hidden)
    vec = torch.randn(2, hidden)

    # Diffusers reference output for each of the 4 steps
    s = F.silu(vec)[:, None, :]
    shift_w, scale_w = last.adaLN_modulation[1].weight.chunk(2)
    base_norm_lin = torch.cat([scale_w, shift_w], dim=0)
    emb = F.linear(s, base_norm_lin) + F.linear(F.linear(s, adaln_a), adaln_b_diffusers)
    ref_scale, ref_shift = emb.chunk(2, dim=-1)
    ref_h = last.norm_final(x) * (1.0 + ref_scale) + ref_shift
    ref_bases = (
        F.linear(ref_h, last.linear.weight.repeat(basis, 1))
        + F.linear(F.linear(ref_h, head_a), head_b)
    ).unflatten(-1, (basis, out_ch))
    ref_out = torch.einsum("bnkc,qk->qbnc", ref_bases, coeffs)

    for step_idx in range(4):
        head.set_step(step_idx)
        actual = wrapped(x, vec)
        assert torch.allclose(actual, ref_out[step_idx], atol=1e-5, rtol=1e-5)


def test_turbo_anyflow_file_and_loading():
    path = resolve_component_file(
        f"{TURBO_REPO}/{TURBO_FILENAME}",
        folder="loras",
        component="FLUX.3 turbo LoRA",
    )
    assert os.path.exists(path), f"Turbo LoRA file does not exist at {path}"

    turbo = Flux3TurboAnyFlow(path, default_steps=4)
    assert len(turbo.lora_weights) == 201
    assert turbo.head_lora_a is not None
    assert turbo.head_lora_a.shape == (256, 3072)
    assert turbo.head_lora_b_bases is not None
    assert turbo.head_lora_b_bases.shape == (128, 128, 256)
    assert turbo.adaln_lora_a is not None
    assert turbo.adaln_lora_a.shape == (256, 3072)
    assert turbo.adaln_lora_b is not None
    assert turbo.adaln_lora_b.shape == (6144, 256)

    # Check 4-step preparation
    assert turbo.fused_head_b is not None
    assert turbo.fused_head_b.shape == (4, 128, 256)
    assert turbo.starts is not None
    assert len(turbo.starts) == 4
    assert len(turbo.step_sigmas) == 5
    assert turbo.step_sigmas[0] == 1.0
    assert turbo.step_sigmas[-1] == 0.0

    # Check 8-step preparation
    turbo.prepare_steps(8)
    assert turbo.fused_head_b.shape == (8, 128, 256)
    assert len(turbo.starts) == 8
    assert len(turbo.step_sigmas) == 9
    assert turbo.step_sigmas[0] == 1.0
    assert turbo.step_sigmas[-1] == 0.0


def test_turbo_anyflow_activation_and_cleanup():
    path = resolve_component_file(
        f"{TURBO_REPO}/{TURBO_FILENAME}",
        folder="loras",
        component="FLUX.3 turbo LoRA",
    )
    turbo = Flux3TurboAnyFlow(path, default_steps=4)

    params = Flux3TransformerParams(depth=1, depth_single_blocks=2)
    model = Flux3Transformer(params).to(torch.bfloat16)

    orig_last_layer = model.final_layer["image"]
    orig_linear = orig_last_layer.linear
    assert isinstance(orig_linear, nn.Linear)
    assert not hasattr(model, "set_turbo_step")

    hooks_before = sum(len(m._forward_hooks) for m in model.modules())

    with turbo.activate(model, steps=4):
        assert isinstance(model.final_layer["image"], AnyFlow2LastLayer)
        assert isinstance(model.final_layer["image"].linear, AnyFlow2CurvatureHead)
        assert hasattr(model, "set_turbo_step")
        model.set_turbo_step(0)
        assert model.final_layer["image"].linear.index == 0
        model.set_turbo_step(3)
        assert model.final_layer["image"].linear.index == 3

        # 1 (emb_in.image) + 2 (modulations) + 1*6 (content_mode_blocks.image) + 2*6 (single_blocks)
        hooks_inside = sum(len(m._forward_hooks) for m in model.modules())
        assert hooks_inside - hooks_before == 21

        # End-to-end forward pass with hooks and wrapped LastLayer active
        with torch.no_grad():
            out = model(
                ctx=torch.zeros(1, 4, 20480, dtype=torch.bfloat16),
                ctx_ids=torch.zeros(1, 4, 4),
                timesteps_ctx=torch.zeros(1, 4, dtype=torch.bfloat16),
                x_image=torch.zeros(1, 4, 128, dtype=torch.bfloat16),
                x_image_ids=torch.zeros(1, 4, 4),
                x_image_timesteps=torch.ones(1, 4, dtype=torch.bfloat16),
            )
        assert out["x_image"].shape == (1, 4, 128)

    assert model.final_layer["image"] is orig_last_layer
    assert model.final_layer["image"].linear is orig_linear
    assert not hasattr(model, "set_turbo_step")
    hooks_after = sum(len(m._forward_hooks) for m in model.modules())
    assert hooks_after == hooks_before


def test_turbo_anyflow_multiple_sequential_activations():
    path = resolve_component_file(
        f"{TURBO_REPO}/{TURBO_FILENAME}",
        folder="loras",
        component="FLUX.3 turbo LoRA",
    )
    turbo = Flux3TurboAnyFlow(path, default_steps=4)
    params = Flux3TransformerParams(depth=1, depth_single_blocks=1)
    model = Flux3Transformer(params).to(torch.bfloat16)
    orig_last_layer = model.final_layer["image"]
    orig_linear = orig_last_layer.linear

    for step_count in (4, 8, 4):
        with turbo.activate(model, steps=step_count):
            assert isinstance(model.final_layer["image"].linear, AnyFlow2CurvatureHead)
            model.set_turbo_step(step_count - 1)
            assert model.final_layer["image"].linear.index == step_count - 1
        assert model.final_layer["image"] is orig_last_layer
        assert model.final_layer["image"].linear is orig_linear
        assert not hasattr(model, "set_turbo_step")


def test_flux3_pipeline_sigmas_handling():
    from extensions_built_in.diffusion_models.flux3.src.pipeline import Flux3Pipeline

    mock_model = MagicMock()
    mock_model.device_torch = torch.device("cpu")
    mock_model.torch_dtype = torch.bfloat16
    mock_transformer = MagicMock()
    mock_model.transformer = mock_transformer

    pipeline = Flux3Pipeline(mock_model)

    sigmas_with_zero = build_anyflow_sigmas(4)

    cond_embeds = MagicMock()
    cond_embeds.text_embeds = [torch.zeros(16, 20480, dtype=torch.bfloat16)]

    mock_pred = {"x_image": torch.zeros(1, 16, 128, dtype=torch.bfloat16)}
    mock_transformer.return_value = mock_pred
    mock_model.decode_latents.return_value = torch.zeros(1, 3, 64, 64)

    steps_called = []

    def record_step(idx):
        steps_called.append(idx)

    mock_transformer.set_turbo_step = record_step

    images = pipeline(
        conditional_embeds=cond_embeds,
        unconditional_embeds=None,
        height=64,
        width=64,
        num_inference_steps=4,
        sigmas=sigmas_with_zero,
        guidance_scale=1.0,
    )
    assert len(images) == 1
    assert steps_called == [0, 1, 2, 3]


def test_flux3_model_generate_single_image_turbo():
    from extensions_built_in.diffusion_models.flux3.flux3 import Flux3Model
    from toolkit.config_modules import GenerateImageConfig, ModelConfig

    model_config = ModelConfig(
        name_or_path="black-forest-labs/flux-3-image-klein-base",
        arch="flux3",
    )
    flux_model = Flux3Model(
        device="cpu",
        model_config=model_config,
        dtype="bf16",
    )
    params = Flux3TransformerParams(depth=1, depth_single_blocks=1)
    flux_model.model = Flux3Transformer(params).to(torch.bfloat16)
    flux_model.vae = MagicMock()
    flux_model.vae.dtype = torch.bfloat16
    flux_model.vae.device = torch.device("cpu")
    flux_model.vae.decode.return_value = torch.zeros(1, 3, 64, 64)

    pipeline = flux_model.get_generation_pipeline()

    gen_config = GenerateImageConfig(
        prompt="A photo of a cat",
        output_path="/tmp/test.png",
        width=64,
        height=64,
        num_inference_steps=50,
        guidance_scale=3.5,
    )

    cond_embeds = MagicMock()
    cond_embeds.text_embeds = [torch.zeros(16, 20480, dtype=torch.bfloat16)]

    captured_kwargs = {}

    def mock_pipe_call(*args, **kwargs):
        captured_kwargs.update(kwargs)
        from PIL import Image

        return [Image.new("RGB", (64, 64))]

    mock_pipeline = MagicMock(side_effect=mock_pipe_call)

    img = flux_model.generate_single_image(
        pipeline=mock_pipeline,
        gen_config=gen_config,
        conditional_embeds=cond_embeds,
        unconditional_embeds=None,
        generator=torch.Generator().manual_seed(42),
        extra={},
    )
    assert img is not None
    assert captured_kwargs["num_inference_steps"] == 4
    assert captured_kwargs["guidance_scale"] == 1.0
    assert captured_kwargs["sigmas"] == build_anyflow_sigmas(4)


if __name__ == "__main__":
    print("Running test_anyflow_sigmas_and_curvature_coefficients...")
    test_anyflow_sigmas_and_curvature_coefficients()
    print("Running test_key_mapping_and_last_layer_equivalence...")
    test_key_mapping_and_last_layer_equivalence()
    print("Running test_turbo_anyflow_file_and_loading...")
    test_turbo_anyflow_file_and_loading()
    print("Running test_turbo_anyflow_activation_and_cleanup...")
    test_turbo_anyflow_activation_and_cleanup()
    print("Running test_turbo_anyflow_multiple_sequential_activations...")
    test_turbo_anyflow_multiple_sequential_activations()
    print("Running test_flux3_pipeline_sigmas_handling...")
    test_flux3_pipeline_sigmas_handling()
    print("Running test_flux3_model_generate_single_image_turbo...")
    test_flux3_model_generate_single_image_turbo()
    print("ALL TESTS PASSED!")
