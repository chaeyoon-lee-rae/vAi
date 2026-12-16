"""Run the vAi graph's arithmetic in PyTorch from the converted weights and compare it with a reference dump.

    ~/Documents/Light-WAM/.venv/bin/python models/experimental/lightwam/tools/verify_converted.py \
        --weights data/ckpts/lightwam/l1ziang/libero_10 --dump dumps/ep000_f0000_fp32 [--dtype fp16 --residual fp32]

The forward here reads nothing of the original model: only model.safetensors and config.json, and the
dump's inputs (latent, text context, normalized state). It computes what the vAi graph will, in its
order: folded Linears, LayerNorms without affine, half-split RoPE on the reordered heads. So it checks
the conversion first, and it is the layout the C++ port is written against.

--dtype fp16 runs the matmuls and attention in fp16 with fp16 weights, the norms in fp32 as vAi's
kernels do; --residual says what the residual stream is kept in. Together they preview the vAi run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", type=Path, required=True, help="convert_weights.py's output directory")
    p.add_argument("--dump", type=Path, nargs="+", required=True,
                   help="dump_reference.py run directories; with more than one, one summary line each")
    p.add_argument("--dtype", choices=["fp32", "fp16"], default="fp32", help="matmul and attention precision")
    p.add_argument("--residual", choices=["fp32", "fp16"], default="fp32", help="residual stream precision")
    p.add_argument("--device", default="cuda")
    p.add_argument("--json", type=Path, help="also write the comparison here")
    return p.parse_args()


class Graph:
    def __init__(self, weights: dict, cfg: dict, compute, residual, device):
        self.w = {k: v.to(device=device, dtype=compute) for k, v in weights.items()}
        self.freqs = weights["rope.freqs"].to(device=device, dtype=torch.float32)
        self.cfg, self.cd, self.rd, self.device = cfg, compute, residual, device
        m = cfg["model"]
        self.D, self.H, self.Dh = m["hidden_dim"], m["num_heads"], m["head_dim"]
        self.trace: dict[str, torch.Tensor] = {}

    # -- primitives, each as a vAi node computes it
    def linear(self, x, name, residual=None):
        y = x.to(self.cd) @ self.w[f"{name}.weight"].T + self.w[f"{name}.bias"]
        return y if residual is None else residual + y.to(residual.dtype)

    def layer_norm(self, x, eps, name=None):
        w = self.w[f"{name}.weight"].float() if name else None
        b = self.w[f"{name}.bias"].float() if name else None
        return F.layer_norm(x.float(), (x.shape[-1],), w, b, eps).to(self.cd)

    def rms_norm(self, x, name, eps=1e-6):
        x32 = x.float()
        return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps) * self.w[name].float()).to(self.cd)

    def heads(self, x, n):
        return x.view(x.shape[0], n, -1).transpose(0, 1)          # [S, n*d] -> [n, S, d]

    def rope(self, x, positions):
        """Half-split rotation of slot d by positions[:, axis(d)] * freqs[d] (rope.comp, in fp32).

        Grid2D: slot_axis is 1 (row) for d < 32 and 2 (column) after; positions are (0, row, column)."""
        half = self.Dh // 2
        axis = torch.tensor(self.cfg["layout"]["rope"]["slot_axis"], device=self.device)
        angle = positions[:, axis].float() * self.freqs                 # [S, half]
        c, s = torch.cos(angle), torch.sin(angle)
        x1, x2 = x[..., :half].float(), x[..., half:].float()
        return torch.cat([c * x1 - s * x2, s * x1 + c * x2], -1).to(self.cd)

    def attention(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v).transpose(0, 1).reshape(q.shape[1], -1)

    # -- the model
    def forward(self, latent, text, state):
        T = self.trace
        # context: [text | proprio token] -> text_embedding
        token = self.linear(state, "context.proprio")
        ctx = torch.cat([text.to(self.cd), token], 0)
        ctx = self.linear(F.gelu(self.linear(ctx, "context.text_embedding.0"), approximate="tanh"),
                          "context.text_embedding.2")
        T["dit.context"] = ctx

        # patch embedding: Conv2d 2x2 stride 2 on the single frame, tokens in (row, column) order
        x = F.conv2d(latent[:, :, 0].to(self.cd), self.w["patch_embed.weight"], self.w["patch_embed.bias"], stride=2)
        rows, cols = x.shape[-2:]
        x = x.flatten(2)[0].T.contiguous().to(self.rd)                   # [S, D]
        T["dit.patch_embed"] = x
        n = torch.arange(rows * cols, device=self.device)
        positions = torch.stack([torch.zeros_like(n), n // cols, n % cols], 1)

        adapters = self.cfg["model"]["adapter_layers"]
        adapted = []
        for i in range(self.cfg["layout"]["num_blocks"]):
            b = f"blocks.{i}"
            h = self.layer_norm(x, 1e-6)
            q = self.rope(self.heads(self.rms_norm(self.linear(h, f"{b}.self_attn.q"), f"{b}.self_attn.norm_q"), self.H), positions)
            k = self.rope(self.heads(self.rms_norm(self.linear(h, f"{b}.self_attn.k"), f"{b}.self_attn.norm_k"), self.H), positions)
            v = self.heads(self.linear(h, f"{b}.self_attn.v"), self.H)
            x = self.linear(self.attention(q, k, v), f"{b}.self_attn.o", residual=x)

            h = self.layer_norm(x, 1e-6)
            q = self.heads(self.rms_norm(self.linear(h, f"{b}.cross_attn.q"), f"{b}.cross_attn.norm_q"), self.H)
            k = self.heads(self.rms_norm(self.linear(ctx, f"{b}.cross_attn.k"), f"{b}.cross_attn.norm_k"), self.H)
            v = self.heads(self.linear(ctx, f"{b}.cross_attn.v"), self.H)
            x = self.linear(self.attention(q, k, v), f"{b}.cross_attn.o", residual=x)

            h = self.layer_norm(x, 1e-6)
            x = self.linear(F.gelu(self.linear(h, f"{b}.ffn.0"), approximate="tanh"), f"{b}.ffn.2", residual=x)
            T[f"dit.block{i:02d}.out"] = x

            if i in adapters:
                a = f"adapters.{i}"
                x = self.linear(F.gelu(self.linear(self.layer_norm(x, 1e-6), f"{a}.down"), approximate="tanh"),
                                f"{a}.up", residual=x)
                T[f"dit.adapter{i:02d}.out"] = x
                adapted.append(x)

        # action head
        compressed = []
        heads, Q = self.cfg["model"]["pool_heads"], self.cfg["model"]["pool_queries"]
        for li, tokens in enumerate(adapted):
            p = f"head.layers.{li}"
            kv = self.layer_norm(tokens, 1e-5)
            k = self.heads(self.linear(kv, f"{p}.pool.k"), heads)
            v = self.heads(self.linear(kv, f"{p}.pool.v"), heads)
            q = self.heads(self.w[f"{p}.pool.q"], heads)
            o = self.w[f"{p}.pool.merge"] @ self.attention(q, k, v)        # [Q] @ [Q, D] -> [D]
            pooled = self.layer_norm(self.linear(o[None], f"{p}.pool.o"), 1e-5, f"{p}.pool.out_norm")
            T[f"head.layer{li}.adapted.pool.out"] = pooled
            c = self.linear(F.gelu(self.linear(self.layer_norm(pooled, 1e-5), f"{p}.compress.fc1"), approximate="tanh"),
                            f"{p}.compress.fc2")
            T[f"head.layer{li}.compressed"] = c
            compressed.append(c)

        s = self.linear(self.layer_norm(torch.cat(compressed, -1), 1e-5), "head.fused_proj").float()
        T["head.fused_proj"] = s
        for ti in range(self.cfg["model"]["num_trunk_blocks"]):
            t = f"head.trunk.{ti}"
            s = self.linear(F.gelu(self.linear(self.layer_norm(s, 1e-5), f"{t}.fc1"), approximate="tanh"),
                            f"{t}.fc2", residual=s)
            T[f"head.trunk{ti}"] = s
        steps = s + self.w["head.step_table"].float()                      # [T, trunk]
        action = self.linear(F.gelu(self.linear(self.layer_norm(steps, 1e-5), "head.output.0"), approximate="tanh"),
                             "head.output.2")
        T["head.action"] = action
        return action


def compare(ours: torch.Tensor, ref: torch.Tensor) -> dict:
    ours, ref = ours.float().reshape(ref.shape), ref.float()
    d = (ours - ref).abs()
    scale = ref.abs().max().clamp_min(1e-12)
    cos = F.cosine_similarity(ours.flatten(), ref.flatten(), dim=0)
    return {"max_abs": float(d.max()), "rel": float(d.max() / scale), "rmse": float(d.pow(2).mean().sqrt()),
            "cos": float(cos), "ref_max": float(scale)}


def main():
    args = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for enable in (torch.backends.cuda.enable_flash_sdp, torch.backends.cuda.enable_mem_efficient_sdp,
                   torch.backends.cuda.enable_cudnn_sdp):
        enable(False)   # see dump_reference.py: the math backend is the only one exact on this GPU

    cfg = json.loads((args.weights / "config.json").read_text())
    dt = {"fp32": torch.float32, "fp16": torch.float16}
    graph = Graph(load_file(str(args.weights / "model.safetensors")), cfg, dt[args.dtype], dt[args.residual], args.device)

    results = {}
    for dump in args.dump:
        ref = load_file(str(dump / "tensors.safetensors"), device=args.device)
        graph.trace = {}
        with torch.no_grad():
            action = graph.forward(ref["vae.latent"], ref["input.context_text"][0], ref["input.proprio"])
        graph.trace["output.action_normalized"] = action
        rows = {name: compare(ours, ref[name])   # the dump keeps the batch axis; compare() reshapes
                for name, ours in graph.trace.items() if name in ref}
        results[dump.name] = rows

        if len(args.dump) == 1:
            width = max(map(len, rows))
            print(f"{'stage':{width}}  {'max_abs':>10} {'rel':>9} {'rmse':>10} {'cos':>10} {'|ref|max':>9}")
            for name, r in rows.items():
                print(f"{name:{width}}  {r['max_abs']:10.3e} {r['rel']:9.2e} {r['rmse']:10.3e} {r['cos']:10.7f} {r['ref_max']:9.2f}")
        else:
            worst = max(rows.items(), key=lambda kv: kv[1]["rel"])
            a = rows["output.action_normalized"]
            print(f"{dump.name:24s} action max_abs {a['max_abs']:.2e} rel {a['rel']:.2e} cos {a['cos']:.7f}   "
                  f"worst stage {worst[0]} rel {worst[1]['rel']:.2e}")
    if args.json:
        args.json.write_text(json.dumps({"dtype": args.dtype, "residual": args.residual, "runs": results}, indent=1))


if __name__ == "__main__":
    main()
