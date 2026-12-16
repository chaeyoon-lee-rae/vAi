"""Check the three vAi node behaviours the Light-WAM port relies on, on this GPU.

1. Attention at the port's shapes: the action head's pooler (8 heads x Dh 192, 16 queries over
   392 tokens), the DiT self-attention (12 x 128, 392 over 392) and cross-attention (392 over 129),
   all unmasked, against float64 SDPA. FP32 and FP16 activations.
2. Wan's 3D RoPE on the Grid2D path with the freqs slot overwritten after construction, on the
   reference dump's block 0 q / k: the Rope node turns them, and Attention turns Q itself.
   Grid2D needs no positions buffer (the MRoPE one is not bound in pyvai): with one frame the
   frame-axis pairs never turn, so they take frequency 0 and Grid2D's row / column halves carry
   Wan's h and w pairs.
3. LayerNorm without an affine: scale = 1, no shift, eps 1e-6, at the residual stream's range.

Run from the vAi venv with pyvai built; it asks for the GPU on stdin:
    echo 1 | .venv/bin/python models/experimental/lightwam/tools/check_vai_nodes.py --dump <dir>
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

import pyvai
from pyvai import nodes

from convert_weights import rope_layout   # same directory

THETA = 10000.0
GRID_W = 28        # latent 28 x 56 patched by 2 x 2: a 14 x 28 token grid
HEADS, DH = 12, 128
# The cooperative-matrix FA kernels read FP32 operands as FP16 (python/tests/node_check.py's FP16
# tier), so FP32 activations land where FP16 ones do; a wrong index or mask misses by far more.
ATTN_LIMITS = (("fp32", 2e-3), ("fp16", 5e-3))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dump", type=Path, required=True, help="one reference dump directory (an fp32 run)")
    return p.parse_args()


def tensor(a):
    return pyvai.Tensor.from_numpy(np.ascontiguousarray(a, dtype=np.float32))


def run(net, **arrays):
    """One forward; out0 back as float32 numpy (a one-output net returns the tensor itself)."""
    out = net(**{k: tensor(a) for k, a in arrays.items()})
    out = out["out"] if isinstance(out, dict) else out
    return out.to_numpy().astype(np.float32)


def rel(got, want):
    return float(np.abs(got - want).max() / max(np.abs(want).max(), 1e-12))


def cos(got, want):
    a, b = got.ravel().astype(np.float64), want.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def report(name, got, want, limit):
    r = rel(got, want)
    ok = r <= limit
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<44} rel {r:.2e}  cos {cos(got, want):.8f}  (limit {limit:.0e})")
    return ok


def dtype_of(name):
    return pyvai.Dtype.F16 if name == "fp16" else pyvai.Dtype.F32


# --- 1. attention -------------------------------------------------------------------------------

class AttnNet(pyvai.NeuralNet):
    def __init__(self, heads, dh, act, rope=None, grid_w=None, freqs=None):
        super().__init__(w_default_dtype=pyvai.Dtype.F32, o_default_dtype=dtype_of(act))
        self.attn = nodes.AttentionNode(num_q_heads=heads, head_dim=dh, causal=False, rope=rope)
        if grid_w:
            self.attn.set_grid_width(grid_w)
        if act == "fp16":   # cast the inputs, so the kernel reads FP16 as it will in the model
            casts = [nodes.TypeCastNode(o_dtype=pyvai.Dtype.F16) for _ in range(3)]
            for name, slot, cast in zip("qkv", "QKV", casts):
                self.input(name) - cast - slot / self.attn
        else:
            for name, slot in zip("qkv", "QKV"):
                self.input(name) - slot / self.attn
        self.attn - self.output("out")
        if freqs is not None:
            self.attn["freqs"] = tensor(freqs)


def sdpa(q, k, v):
    """float64 reference: q [H, Tq, Dh], k / v [H, Tk, Dh] -> [Tq, H, Dh], vAi's token-major out0."""
    out = F.scaled_dot_product_attention(*(torch.from_numpy(x.astype(np.float64)) for x in (q, k, v)))
    return out.transpose(0, 1).numpy()


def check_attention(rng):
    print("1. Attention (unmasked) vs float64 SDPA")
    cases = [("pooler   8 x Dh192, 16 q over 392 k", 8, 16, 392, 192),
             ("self    12 x Dh128, 392 q over 392 k", 12, 392, 392, 128),
             ("cross   12 x Dh128, 392 q over 129 k", 12, 392, 129, 128)]
    ok = True
    for act, limit in ATTN_LIMITS:
        for name, h, tq, tk, dh in cases:
            # unit-variance q / k after RMSNorm; a few large logits like the real model's
            q = rng.standard_normal((h, tq, dh)) * 1.5
            k = rng.standard_normal((h, tk, dh)) * 1.5
            v = rng.standard_normal((h, tk, dh))
            net = AttnNet(h, dh, act)
            got = run(net, q=q, k=k, v=v)
            again = run(net, q=q, k=k, v=v)
            ok &= report(f"{act}  {name}", got, sdpa(q, k, v), limit)
            if not np.array_equal(got, again):
                print("        second forward differs from the first")
                ok = False
    return ok


# --- 2. RoPE ------------------------------------------------------------------------------------

def grid2d_layout():
    """The converter's own layout (convert_weights.rope_layout), so the check and the weights agree:
    (perm, freqs), vAi element e of a head is Wan element perm[e], freqs[s] slot s's frequency."""
    layout = rope_layout(DH, THETA)
    return np.asarray(layout["perm"]), layout["freqs"].numpy().astype(np.float32)


def to_vai_heads(x, perm):
    """[1, T, H * Dh] in Wan's layout -> [H, T, Dh] in vAi's half-split slots."""
    t = x.shape[1]
    return np.ascontiguousarray(x.reshape(t, HEADS, DH)[:, :, perm].transpose(1, 0, 2))


class RopeNet(pyvai.NeuralNet):
    def __init__(self, freqs, act):
        super().__init__(w_default_dtype=pyvai.Dtype.F32, o_default_dtype=dtype_of(act))
        rope = pyvai.RopeConfig(pos_type=pyvai.RopePosType.GRID2D, tile_size=1)
        self.rope = nodes.RopeNode(head_dim=DH, rope=rope)
        self.rope.set_grid_width(GRID_W)
        self.input("x") - self.rope - self.output("out")
        self.rope["freqs"] = tensor(freqs)


def check_rope(dump):
    print("2. Wan RoPE on Grid2D, freqs overwritten, on the dump's block 0 q / k")
    with safe_open(dump / "tensors.safetensors", "np") as f:
        get = lambda k: f.get_tensor(f"dit.block00.self_attn.{k}")
        norm_q, norm_k, q_rope, k_rope, v = (get(k) for k in ("norm_q", "norm_k", "q_rope", "k_rope", "v"))
    perm, freqs = grid2d_layout()
    ok = True
    for act, limit in (("fp32", 1e-5), ("fp16", 2e-3)):
        net = RopeNet(freqs, act)
        for name, x, want in (("q", norm_q, q_rope), ("k", norm_k, k_rope)):
            got = run(net, x=to_vai_heads(x, perm))
            ok &= report(f"{act}  Rope node, {name}", got, to_vai_heads(want, perm), limit)

    # Attention turning Q itself (the FA kernels turn Q as they stage it), K turned by the dump
    rope = pyvai.RopeConfig(pos_type=pyvai.RopePosType.GRID2D, tile_size=1)
    qv, kv, vv = to_vai_heads(norm_q, perm), to_vai_heads(k_rope, perm), to_vai_heads(v, perm)
    want = sdpa(to_vai_heads(q_rope, perm), kv, vv)
    for act, limit in ATTN_LIMITS:
        net = AttnNet(HEADS, DH, act, rope=rope, grid_w=GRID_W, freqs=freqs)
        got = run(net, q=qv, k=kv, v=vv)
        ok &= report(f"{act}  Attention turning Q, self-attn out", got, want, limit)
    return ok


# --- 3. LayerNorm without affine -----------------------------------------------------------------

class LayerNormNet(pyvai.NeuralNet):
    def __init__(self, act, dim):
        super().__init__(w_default_dtype=pyvai.Dtype.F32, o_default_dtype=dtype_of(act))
        self.ln = nodes.LayerNormNode(eps=1e-6)
        if act == "fp16":
            self.input("x") - nodes.TypeCastNode(o_dtype=pyvai.Dtype.F16) - self.ln - self.output("out")
        else:
            self.input("x") - self.ln - self.output("out")
        self.ln["scale"] = tensor(np.ones(dim))


def check_layer_norm(dump, rng):
    print("3. LayerNorm, scale = 1 and no shift, eps 1e-6")
    with safe_open(dump / "tensors.safetensors", "np") as f:
        real = f.get_tensor("dit.block19.out")[0]          # the stream at its largest, ~400
    synthetic = rng.standard_normal((392, 1536)) * 60 + rng.standard_normal(1536) * 30
    ok = True
    for act, limit in (("fp32", 1e-5), ("fp16", 2e-3)):
        net = LayerNormNet(act, 1536)
        for name, x in (("block 19 output (dump)", real), ("synthetic, offset rows", synthetic)):
            want = F.layer_norm(torch.from_numpy(x.astype(np.float64)), (1536,), eps=1e-6).numpy()
            got = run(net, x=x)
            ok &= report(f"{act}  {name}  max|x| {np.abs(x).max():.0f}", got, want, limit)
    return ok


def main():
    args = parse_args()
    pyvai.init_vai_engine()
    rng = np.random.default_rng(0)
    results = {"attention": check_attention(rng), "rope": check_rope(args.dump),
               "layer_norm": check_layer_norm(args.dump, rng)}
    print("\n" + "  ".join(f"{k}: {'PASS' if v else 'FAIL'}" for k, v in results.items()))
    raise SystemExit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
