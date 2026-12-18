"""Varlen attention shim for Mage-Flow.

The reference implementation (github.com/microsoft/Mage) runs every attention
call through flash-attn's ``flash_attn_varlen_func`` so that several
variable-length samples can be packed into one sequence and kept isolated via
``cu_seqlens``. This shim exposes the same function with the FA2 calling
convention, falling back to a per-sequence ``torch.scaled_dot_product_attention``
loop when flash-attn is not installed (functionally equivalent for the dense /
non-causal path the DiT uses, just slower).
"""

from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn.functional as F

try:
    from torch.nn.attention.varlen import varlen_attn as _varlen_attn
except ImportError:
    _varlen_attn = None


def _sdpa_varlen(
    q,
    k,
    v,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    max_seqlen_q=None,
    max_seqlen_k=None,
    dropout_p: float = 0.0,
    softmax_scale=None,
    causal: bool = False,
    **_unused: Any,
):
    """FA2-varlen-compatible SDPA fallback: single-seq SDPA, PyTorch varlen_attn, or per-seq loop."""
    if (
        cu_seqlens_q is not None
        and cu_seqlens_k is not None
        and cu_seqlens_q.shape[0] == 2
        and cu_seqlens_k.shape[0] == 2
    ):
        q_i = q.transpose(0, 1).unsqueeze(0)
        k_i = k.transpose(0, 1).unsqueeze(0)
        v_i = v.transpose(0, 1).unsqueeze(0)
        out_i = F.scaled_dot_product_attention(
            q_i,
            k_i,
            v_i,
            attn_mask=None,
            dropout_p=dropout_p,
            is_causal=causal,
            scale=softmax_scale,
        )
        return out_i.squeeze(0).transpose(0, 1).contiguous()

    if (
        _varlen_attn is not None
        and cu_seqlens_q is not None
        and cu_seqlens_k is not None
        and q.is_cuda
        and q.dtype in (torch.float16, torch.bfloat16)
        and dropout_p == 0.0
        and (
            torch.backends.cuda.flash_sdp_enabled()
            or torch.backends.cuda.cudnn_sdp_enabled()
        )
    ):
        cu_q = (
            cu_seqlens_q
            if cu_seqlens_q.dtype == torch.int32
            else cu_seqlens_q.to(torch.int32)
        )
        cu_k = (
            cu_seqlens_k
            if cu_seqlens_k.dtype == torch.int32
            else cu_seqlens_k.to(torch.int32)
        )
        max_q = q.shape[0] if max_seqlen_q is None else max_seqlen_q
        max_k = k.shape[0] if max_seqlen_k is None else max_seqlen_k
        return _varlen_attn(
            q,
            k,
            v,
            cu_q,
            cu_k,
            max_q,
            max_k,
            scale=softmax_scale,
            window_size=(-1, 0) if causal else (-1, -1),
        )

    cu_q = cu_seqlens_q.tolist()
    cu_k = cu_seqlens_k.tolist()
    outs = []
    for qs, qe, ks, ke in zip(cu_q[:-1], cu_q[1:], cu_k[:-1], cu_k[1:]):
        # (s, h, d) -> (1, h, s, d)
        q_i = q[qs:qe].transpose(0, 1).unsqueeze(0)
        k_i = k[ks:ke].transpose(0, 1).unsqueeze(0)
        v_i = v[ks:ke].transpose(0, 1).unsqueeze(0)
        out_i = F.scaled_dot_product_attention(
            q_i,
            k_i,
            v_i,
            attn_mask=None,
            dropout_p=dropout_p,
            is_causal=causal,
            scale=softmax_scale,
        )
        outs.append(out_i.squeeze(0).transpose(0, 1))
    return torch.cat(outs, dim=0).contiguous()


try:
    from flash_attn import flash_attn_varlen_func as _RESOLVED_FN

    _HAS_FLASH_ATTN = True
except ImportError:
    _RESOLVED_FN = _sdpa_varlen
    _HAS_FLASH_ATTN = False


def has_flash_attn() -> bool:
    return _HAS_FLASH_ATTN


def flash_attn_varlen_func(*args, **kwargs):
    return _RESOLVED_FN(*args, **kwargs)


__all__ = ["flash_attn_varlen_func", "has_flash_attn"]
