"""FLUX.3 klein turbo AnyFlow 2.0 student support.

Accelerates sample generation for FLUX.3 klein base from 50 steps down to
4 steps (or arbitrary step counts) using NVIDIA's AnyFlow 2.0 LoRA:
  ``dc-ai/AnyFlow2-LoRA-Collections``
  (``FLUX.3-Klevin-Base/AnyFlow2-FLUX.3-Klevin-Base-4step.pt``).

The AnyFlow 2.0 adapter combines:
  - Rank-256 EMA LoRA weights across image blocks, single blocks, image
    modulations, image input projection, and output adaLN modulation (202
    linear layers, excluding ``image_cond``, ``txt``, ``timestep_embedder``,
    and ``context_embedder``).
  - A continuous curvature output head (``num_horizon_basis=128``,
    ``shift=6.93``) whose basis projections are analytically integrated over
    each sampling interval ``[t_curr, t_prev]`` and fused per step into a
    lightweight rank-256 LoRA delta on top of ``final_layer.image.linear``.
  - Guidance distillation, enabling single-pass sampling at
    ``guidance_scale=1.0``.
"""

from contextlib import contextmanager
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors

from toolkit.sample_sigmas import sigmas_with_terminal

DEFAULT_SHIFT = 6.93
DEFAULT_NUM_HORIZON_BASIS = 128

_DIFFUSERS_PREFIX_MAP = (
    ("x_embedders.", "emb_in."),
    ("context_embedder", "txt_in"),
    ("mode_blocks.", "content_mode_blocks."),
    ("single_transformer_blocks.", "single_blocks."),
)

_DIFFUSERS_BLOCK_SUFFIX_MAP = (
    (".attn.to_q", ".q_proj"),
    (".attn.to_k", ".k_proj"),
    (".attn.to_v", ".v_proj"),
    (".attn.to_out.0", ".attn_out"),
    (".ff.linear_in", ".mlp_in"),
    (".ff.linear_out", ".mlp_out"),
)


def build_anyflow_sigmas(
    steps: int = 4,
    shift: float = DEFAULT_SHIFT,
) -> List[float]:
    """Timeshifted flow-matching schedule from 1.0 (noise) to 0.0 (clean)."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    raw = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64)
    if shift == 1.0:
        return raw.float().tolist()
    sigmas = shift * raw / (1.0 + (shift - 1.0) * raw)
    return sigmas.float().tolist()


def _raw_time(sigma: torch.Tensor, shift: float) -> torch.Tensor:
    sigma = sigma.double()
    return sigma / (shift - (shift - 1.0) * sigma)


def curvature_coefficients(
    query_timesteps: torch.Tensor,
    query_r_timesteps: torch.Tensor,
    num_horizon_basis: int = DEFAULT_NUM_HORIZON_BASIS,
    shift: float = DEFAULT_SHIFT,
) -> torch.Tensor:
    """Exact analytical hat-basis integration weights over ``[query_timesteps, query_r_timesteps]``."""
    if num_horizon_basis < 1 or shift <= 0:
        raise ValueError("AnyFlow2 basis count and shift must be positive.")

    start, end = torch.broadcast_tensors(
        1.0 - _raw_time(query_timesteps, shift),
        1.0 - _raw_time(query_r_timesteps, shift),
    )
    eps = 1e-5
    in_range = (
        (start >= -eps)
        & (start <= 1.0 + eps)
        & (end >= -eps)
        & (end <= 1.0 + eps)
        & (start <= end + eps)
    )
    if not torch.all(in_range):
        raise ValueError("Query intervals must follow descending raw time within [0, 1].")

    start, end = start.clamp(0.0, 1.0), end.clamp(0.0, 1.0)
    if num_horizon_basis == 1:
        return torch.ones(*start.shape, 1, device=start.device, dtype=torch.float32)

    centers = torch.linspace(
        0.0, 1.0, num_horizon_basis, device=start.device, dtype=start.dtype
    )
    spacing = 1.0 / (num_horizon_basis - 1)
    point = (1.0 - (start[..., None] - centers).abs() / spacing).clamp_min(0.0)
    k = shift - 1.0

    def integrate(
        left: torch.Tensor,
        right: torch.Tensor,
        slope: float,
        value: torch.Tensor,
    ) -> torch.Tensor:
        length = (right - left).clamp_min(0.0)
        zl = 1.0 + k * (1.0 - left)
        zr = zl - k * length
        mass = shift * length / (zl * zr)
        beta = k * length / zl
        small = beta.abs() < 1e-3
        safe = torch.where(small, torch.full_like(beta, 0.5), beta)
        fraction = (safe + (1.0 - safe) * torch.log1p(-safe)) / safe.square()
        fraction = torch.where(
            small,
            0.5 + beta / 6.0 + beta.square() / 12.0 + beta.pow(3) / 20.0,
            fraction,
        )
        return mass * (value + slope * length * fraction)

    left = torch.maximum(start[..., None], centers - spacing)
    right = torch.minimum(end[..., None], centers)
    rising = integrate(left, right, 1.0 / spacing, 1.0 + (left - centers) / spacing)

    left = torch.maximum(start[..., None], centers)
    right = torch.minimum(end[..., None], centers + spacing)
    falling = integrate(left, right, -1.0 / spacing, 1.0 - (left - centers) / spacing)

    delta = shift * (end - start) / ((1.0 + k * (1.0 - start)) * (1.0 + k * (1.0 - end)))
    average = (rising + falling) / torch.where(
        delta == 0, torch.ones_like(delta), delta
    )[..., None]
    return torch.where(((end - start) < 1e-6)[..., None], point, average).float()


def map_diffusers_key_to_bfl(module_name: str) -> Tuple[str, bool]:
    """Map a diffusers ``Flux3Transformer2DModel`` module name to ``Flux3Transformer``.

    Returns ``(bfl_module_name, swap_scale_shift)``, where ``swap_scale_shift`` is
    True when mapping ``norm_out.linear`` (diffusers ``[scale, shift]``) to
    ``final_layer.image.adaLN_modulation.1`` (BFL ``[shift, scale]``).
    """
    if module_name == "norm_out.linear":
        return "final_layer.image.adaLN_modulation.1", True
    if module_name in ("proj_out.basis_proj", "proj_out"):
        return "final_layer.image.linear", False

    mapped = module_name
    for old_prefix, new_prefix in _DIFFUSERS_PREFIX_MAP:
        if mapped.startswith(old_prefix):
            mapped = new_prefix + mapped[len(old_prefix):]
            break

    if mapped.endswith(".linear") and (
        "early_stream_modulations." in mapped or "single_stream_modulations." in mapped
    ):
        mapped = mapped[: -len(".linear")] + ".lin"

    for old_suffix, new_suffix in _DIFFUSERS_BLOCK_SUFFIX_MAP:
        if mapped.endswith(old_suffix):
            mapped = mapped[: -len(old_suffix)] + new_suffix
            break

    return mapped, False


def _swap_halves(tensor: torch.Tensor) -> torch.Tensor:
    first, second = tensor.chunk(2, dim=0)
    return torch.cat((second, first), dim=0)


class AnyFlow2CurvatureHead(nn.Module):
    """Per-step fused curvature readout replacing ``final_layer.image.linear``."""

    def __init__(
        self,
        orig_linear: nn.Module,
        lora_a: torch.Tensor,
        fused_lora_b: torch.Tensor,
        coeff_sums: Optional[torch.Tensor] = None,
        starts: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.orig_linear = orig_linear
        self.lora_a = lora_a  # (rank, in_features)
        self.fused_lora_b = fused_lora_b  # (steps, out_features, rank) pre-scaled
        self.coeff_sums = coeff_sums  # (steps,)
        self.starts = starts  # (steps,) starting sigma values
        self.index = 0
        self._cache_a: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}
        self._cache_b: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def set_step(self, step_idx: int) -> None:
        self.index = min(max(0, step_idx), len(self.fused_lora_b) - 1)

    def set_step_by_sigma(self, sigma: float) -> None:
        if self.starts is not None:
            self.index = int((self.starts - sigma).abs().argmin())

    def clear_cache(self) -> None:
        self._cache_a.clear()
        self._cache_b.clear()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        key = (x.device, x.dtype)
        if key not in self._cache_a:
            self._cache_a[key] = self.lora_a.to(device=x.device, dtype=x.dtype)
            self._cache_b[key] = self.fused_lora_b.to(device=x.device, dtype=x.dtype)
        idx = min(max(0, self.index), len(self.fused_lora_b) - 1)
        base_out = self.orig_linear(x)
        lora_out = F.linear(F.linear(x, self._cache_a[key]), self._cache_b[key][idx])
        if self.coeff_sums is not None:
            coeff_sum = float(self.coeff_sums[idx].item())
            if abs(coeff_sum - 1.0) > 1e-6:
                base_out = base_out * coeff_sum
        return base_out + lora_out.to(base_out.dtype)


class AnyFlow2LastLayer(nn.Module):
    """Temporary wrapper around ``LastLayer`` applying output adaLN + curvature head LoRAs.

    ``Flux3Transformer``'s ``LastLayer.forward`` reads ``adaLN_modulation[1].weight``
    directly rather than invoking the linear module, so a forward hook on
    ``adaLN_modulation.1`` would not run. Wrapping ``final_layer["image"]`` lets us
    apply the ``norm_out.linear`` LoRA delta alongside ``AnyFlow2CurvatureHead``.
    """

    def __init__(
        self,
        orig_last_layer: nn.Module,
        head: AnyFlow2CurvatureHead,
        adaln_lora_a: Optional[torch.Tensor] = None,
        adaln_lora_b: Optional[torch.Tensor] = None,
        adaln_scale: float = 1.0,
    ):
        super().__init__()
        self.orig_last_layer = orig_last_layer
        self.norm_final = orig_last_layer.norm_final
        self.adaLN_modulation = orig_last_layer.adaLN_modulation
        self.linear = head
        self.adaln_lora_a = adaln_lora_a
        self.adaln_lora_b = adaln_lora_b
        self.adaln_scale = adaln_scale
        self._cache_adaln: Dict[
            Tuple[torch.device, torch.dtype],
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}

    def clear_cache(self) -> None:
        self._cache_adaln.clear()
        self.linear.clear_cache()

    def forward(self, x: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        if vec.ndim == 2:
            vec = vec[:, None, :]
        s = self.orig_last_layer.adaLN_modulation[0](vec)
        adaln_lin = self.orig_last_layer.adaLN_modulation[1]
        use_raw_weight = (
            hasattr(adaln_lin, "weight")
            and not getattr(adaln_lin, "is_ostris_quantized", False)
            and "forward" not in adaln_lin.__dict__
        )
        if use_raw_weight:
            shift_w, scale_w = adaln_lin.weight.chunk(2)
            base_shift = F.linear(s, shift_w)
            base_scale = F.linear(s, scale_w)
        else:
            base_shift, base_scale = adaln_lin(s).chunk(2, dim=-1)

        if self.adaln_lora_a is not None and self.adaln_lora_b is not None:
            key = (s.device, s.dtype)
            if key not in self._cache_adaln:
                a = self.adaln_lora_a.to(device=s.device, dtype=s.dtype)
                b_scaled = (self.adaln_lora_b * self.adaln_scale).to(
                    device=s.device, dtype=s.dtype
                )
                b_shift, b_scale = b_scaled.chunk(2, dim=0)
                self._cache_adaln[key] = (a, b_shift, b_scale)
            a, b_shift, b_scale = self._cache_adaln[key]
            h = F.linear(s, a)
            base_shift = base_shift + F.linear(h, b_shift)
            base_scale = base_scale + F.linear(h, b_scale)

        x = self.orig_last_layer.norm_final(x)
        x = x * (base_scale + 1) + base_shift
        return self.linear(x)


class LoRAHook:
    """Forward hook adding the LoRA delta to a linear layer's output."""

    def __init__(self, lora_a: torch.Tensor, lora_b: torch.Tensor, scale: float = 1.0):
        self.lora_a = lora_a  # (rank, in_dim)
        self.lora_b = lora_b  # (out_dim, rank)
        self.scale = scale
        self._cache_a: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}
        self._cache_b: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def clear_cache(self) -> None:
        self._cache_a.clear()
        self._cache_b.clear()

    def __call__(
        self, module: nn.Module, args: Tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> torch.Tensor:
        x = args[0]
        key = (x.device, x.dtype)
        if key not in self._cache_a:
            self._cache_a[key] = self.lora_a.to(device=x.device, dtype=x.dtype)
            b = self.lora_b.to(device=x.device, dtype=x.dtype)
            self._cache_b[key] = b * self.scale if self.scale != 1.0 else b
        delta = F.linear(F.linear(x, self._cache_a[key]), self._cache_b[key])
        return output + delta.to(output.dtype)


def _strip_lora_key(key: str) -> Tuple[Optional[str], Optional[str]]:
    """Extract ``(module_path, kind)`` where ``kind`` is ``lora_A``, ``lora_B``, or ``alpha``."""
    clean = key
    for prefix in ("base_model.model.", "diffusion_model.", "transformer."):
        if clean.startswith(prefix):
            clean = clean[len(prefix):]

    for suffix in (
        ".lora_A.real.weight",
        ".lora_A.default.weight",
        ".lora_A.weight",
    ):
        if clean.endswith(suffix):
            return clean[: -len(suffix)], "lora_A"

    for suffix in (
        ".lora_B.real.weight",
        ".lora_B.default.weight",
        ".lora_B.weight",
    ):
        if clean.endswith(suffix):
            return clean[: -len(suffix)], "lora_B"

    if clean.endswith(".alpha"):
        return clean[: -len(".alpha")], "alpha"

    return None, None


class Flux3TurboAnyFlow:
    """Manager for FLUX.3 AnyFlow 2.0 turbo LoRA weights and curvature schedules."""

    _HEAD_MODULE = "final_layer.image.linear"
    _ADALN_MODULE = "final_layer.image.adaLN_modulation.1"

    def __init__(
        self,
        weight_path: str,
        default_steps: int = 4,
        shift: float = DEFAULT_SHIFT,
        num_horizon_basis: int = DEFAULT_NUM_HORIZON_BASIS,
    ):
        self.weight_path = weight_path
        self.default_steps = default_steps
        self.shift = float(shift)
        self.num_horizon_basis = int(num_horizon_basis)

        self.lora_weights: Dict[str, dict] = {}
        self.head_lora_a: Optional[torch.Tensor] = None
        self.head_lora_b_bases: Optional[torch.Tensor] = None
        self.head_scale: float = 1.0
        self.adaln_lora_a: Optional[torch.Tensor] = None
        self.adaln_lora_b: Optional[torch.Tensor] = None
        self.adaln_scale: float = 1.0

        self.fused_head_b: Optional[torch.Tensor] = None
        self.coeff_sums: Optional[torch.Tensor] = None
        self.starts: Optional[torch.Tensor] = None
        self.step_sigmas: Optional[List[float]] = None
        self.current_steps: Optional[int] = None
        self._load()

    def _load_raw_state_dict(self) -> Dict[str, torch.Tensor]:
        if self.weight_path.endswith(".safetensors"):
            return load_safetensors(self.weight_path, device="cpu")

        ckpt = torch.load(
            self.weight_path, map_location="cpu", weights_only=True, mmap=True
        )
        if not isinstance(ckpt, dict):
            raise TypeError(
                f"Expected AnyFlow2 checkpoint dict in {self.weight_path}, got {type(ckpt).__name__}"
            )
        for key in ("ema", "state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
        return ckpt

    def _load(self) -> None:
        state_dict = self._load_raw_state_dict()
        parsed: Dict[str, dict] = {}
        swap_flags: Dict[str, bool] = {}

        for raw_key, tensor in state_dict.items():
            raw_mname, kind = _strip_lora_key(raw_key)
            if raw_mname is None or kind is None:
                continue
            bfl_mname, swap_halves = map_diffusers_key_to_bfl(raw_mname)
            parsed.setdefault(bfl_mname, {})[kind] = tensor
            if swap_halves:
                swap_flags[bfl_mname] = True

        for w in parsed.values():
            if "lora_A" in w:
                rank = w["lora_A"].shape[0]
                alpha = float(w.get("alpha", rank))
                w["scale"] = alpha / rank

        # Separate the curvature output head and output adaLN modulation from regular hooks
        head_weights = parsed.pop(self._HEAD_MODULE, None)
        if head_weights is None or "lora_A" not in head_weights or "lora_B" not in head_weights:
            raise KeyError(
                f"AnyFlow2 checkpoint {self.weight_path} is missing curvature head LoRA weights "
                f"({self._HEAD_MODULE})"
            )

        self.head_lora_a = head_weights["lora_A"]
        head_b = head_weights["lora_B"]
        rank = self.head_lora_a.shape[0]
        if head_b.shape[0] % self.num_horizon_basis != 0:
            raise ValueError(
                f"Curvature head lora_B shape {tuple(head_b.shape)} is not divisible by "
                f"num_horizon_basis={self.num_horizon_basis}"
            )
        out_features = head_b.shape[0] // self.num_horizon_basis
        self.head_lora_b_bases = head_b.view(self.num_horizon_basis, out_features, rank)
        self.head_scale = float(head_weights.get("scale", 1.0))

        adaln_weights = parsed.pop(self._ADALN_MODULE, None)
        if adaln_weights is not None and "lora_A" in adaln_weights and "lora_B" in adaln_weights:
            self.adaln_lora_a = adaln_weights["lora_A"]
            adaln_b = adaln_weights["lora_B"]
            if swap_flags.get(self._ADALN_MODULE, False):
                adaln_b = _swap_halves(adaln_b)
            self.adaln_lora_b = adaln_b
            self.adaln_scale = float(adaln_weights.get("scale", 1.0))

        self.lora_weights = parsed
        self.prepare_steps(self.default_steps)

    def prepare_steps(
        self,
        steps: int = 4,
        sigmas: Optional[List[float]] = None,
    ) -> None:
        if sigmas is not None:
            target_sigmas = [float(s) for s in sigmas]
            if len(target_sigmas) == 0 or target_sigmas[-1] != 0.0:
                target_sigmas = sigmas_with_terminal(target_sigmas)
        else:
            target_sigmas = build_anyflow_sigmas(steps, shift=self.shift)

        if (
            self.fused_head_b is not None
            and self.step_sigmas == target_sigmas
        ):
            return

        grid = torch.tensor(target_sigmas, dtype=torch.float64)
        coeffs = curvature_coefficients(
            grid[:-1],
            grid[1:],
            num_horizon_basis=self.num_horizon_basis,
            shift=self.shift,
        )
        self.coeff_sums = coeffs.sum(dim=-1)
        self.fused_head_b = (
            torch.einsum("qk,kor->qor", coeffs, self.head_lora_b_bases.float())
            * self.head_scale
        ).to(self.head_lora_a.dtype)
        self.starts = grid[:-1].float()
        self.step_sigmas = target_sigmas
        self.current_steps = len(target_sigmas) - 1

    @contextmanager
    def activate(
        self,
        transformer: nn.Module,
        steps: int = 4,
        sigmas: Optional[List[float]] = None,
    ):
        """Temporarily activate AnyFlow 2.0 LoRA hooks and continuous curvature head."""
        self.prepare_steps(steps=steps, sigmas=sigmas)
        modules = dict(transformer.named_modules())
        hook_handles = []
        active_hooks: List[LoRAHook] = []

        for mname, weights in self.lora_weights.items():
            if "lora_A" not in weights or "lora_B" not in weights:
                continue
            if mname in modules:
                hook = LoRAHook(
                    weights["lora_A"],
                    weights["lora_B"],
                    scale=weights.get("scale", 1.0),
                )
                active_hooks.append(hook)
                hook_handles.append(modules[mname].register_forward_hook(hook))

        has_final_layer = (
            hasattr(transformer, "final_layer")
            and "image" in transformer.final_layer
            and hasattr(transformer.final_layer["image"], "linear")
        )
        orig_last_layer = None
        last_layer_wrapper = None
        if has_final_layer:
            orig_last_layer = transformer.final_layer["image"]
            head = AnyFlow2CurvatureHead(
                orig_last_layer.linear,
                self.head_lora_a,
                self.fused_head_b,
                coeff_sums=self.coeff_sums,
                starts=self.starts,
            )
            last_layer_wrapper = AnyFlow2LastLayer(
                orig_last_layer,
                head=head,
                adaln_lora_a=self.adaln_lora_a,
                adaln_lora_b=self.adaln_lora_b,
                adaln_scale=self.adaln_scale,
            )
            transformer.final_layer["image"] = last_layer_wrapper
            transformer.set_turbo_step = head.set_step

        try:
            yield self
        finally:
            for h in hook_handles:
                h.remove()
            for hook in active_hooks:
                hook.clear_cache()
            if has_final_layer and orig_last_layer is not None:
                transformer.final_layer["image"] = orig_last_layer
                if hasattr(transformer, "set_turbo_step"):
                    delattr(transformer, "set_turbo_step")
            if last_layer_wrapper is not None:
                last_layer_wrapper.clear_cache()
