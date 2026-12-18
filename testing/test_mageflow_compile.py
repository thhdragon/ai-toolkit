import os
import sys
import unittest

import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from extensions_built_in.diffusion_models.mageflow.src.pipeline import lens_to_cu
from extensions_built_in.diffusion_models.mageflow.src.transformer import (
    MageFlow,
    MageFlowParams,
)


def _tiny_params():
    return MageFlowParams(
        in_channels=16,
        out_channels=16,
        context_in_dim=32,
        hidden_size=64,
        num_heads=4,
        depth=1,
        axes_dim=[4, 6, 6],
        checkpoint=False,
    )


def _make_inputs(shapes, t_lens, device, dtype):
    b = len(shapes)
    img_parts = [torch.randn(h * w, 16, device=device, dtype=dtype) for _, h, w in shapes]
    img = torch.cat(img_parts, dim=0).unsqueeze(0).requires_grad_(True)
    txt = torch.randn(1, sum(t_lens), 32, device=device, dtype=dtype, requires_grad=True)
    t = torch.rand(b, device=device, dtype=dtype)
    img_shapes = [shapes]
    img_cu = lens_to_cu([h * w for _, h, w in shapes], device)
    txt_cu = lens_to_cu(t_lens, device)
    return img, txt, t, img_shapes, img_cu, txt_cu


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class TestMageFlowCompile(unittest.TestCase):
    def _assert_compile_parity(self, shapes, t_lens, block_compile=False):
        torch.manual_seed(0)
        torch._dynamo.reset()
        device = torch.device("cuda")
        dtype = torch.bfloat16
        model = MageFlow(_tiny_params()).to(device=device, dtype=dtype)

        img, txt, t, img_shapes, img_cu, txt_cu = _make_inputs(
            shapes, t_lens, device, dtype
        )
        out_eager = model(img, txt, t, img_shapes, img_cu, txt_cu)
        grad_out = torch.randn_like(out_eager)
        out_eager.backward(grad_out)
        img_grad_eager = img.grad.detach().clone()
        txt_grad_eager = txt.grad.detach().clone()
        model.zero_grad(set_to_none=True)

        if block_compile:
            for i, blk in enumerate(model.transformer_blocks):
                model.transformer_blocks[i] = torch.compile(
                    blk, dynamic=True, fullgraph=True
                )
            compiled = model
        else:
            compiled = torch.compile(model, dynamic=True, fullgraph=False)

        img_c = img.detach().clone().requires_grad_(True)
        txt_c = txt.detach().clone().requires_grad_(True)
        out_comp = compiled(img_c, txt_c, t, img_shapes, img_cu, txt_cu)
        out_comp.backward(grad_out)
        torch.cuda.synchronize()

        torch.testing.assert_close(out_comp, out_eager, rtol=5e-2, atol=5e-2)
        torch.testing.assert_close(img_c.grad, img_grad_eager, rtol=5e-2, atol=5e-2)
        torch.testing.assert_close(txt_c.grad, txt_grad_eager, rtol=5e-2, atol=5e-2)

    def test_whole_model_compile_single_sample(self):
        self._assert_compile_parity([(1, 8, 8)], [6], block_compile=False)

    def test_whole_model_compile_multi_sample(self):
        self._assert_compile_parity([(1, 8, 8), (1, 6, 10)], [6, 9], block_compile=False)

    def test_block_compile_fullgraph_single_sample(self):
        self._assert_compile_parity([(1, 8, 8)], [6], block_compile=True)


if __name__ == "__main__":
    unittest.main()
