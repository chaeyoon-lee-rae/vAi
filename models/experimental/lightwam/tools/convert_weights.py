"""Convert a released Light-WAM checkpoint into the weights the vAi port loads.

    python models/experimental/lightwam/tools/convert_weights.py \
        --run-dir ~/Documents/Light-WAM/checkpoints/lightwam/lightwam_libero_10 \
        --out data/ckpts/lightwam/l1ziang/libero_10

Reads only the run's config.yaml and checkpoints/weights/*.pt; the original code is not needed. The
checkpoint carries every backbone weight (the frozen Wan2.1-T2V-1.3B ones rounded to bf16), so the
Wan file is not read either. Writes <out>/model.safetensors (fp32) and <out>/config.json.

What changes on the way, all in fp64/fp32 so the one rounding left is the loader's to fp16:

  LoRA        every merged into its Linear: W + (alpha / rank) * up @ down
  AdaLN       the observation frame's timestep is 0, so each block's (shift, scale, gate) is a constant:
              LN(x) * (1 + scale) + shift -> W  becomes  W * (1 + scale), W @ shift + b
              gate * W x                        becomes  (gate * W) x
  LayerNorm   an affine LayerNorm whose only reader is one Linear folds into it the same way, leaving
              plain LayerNorm; the pooler's output_norm feeds another LayerNorm and keeps its affine
  RoPE        Wan turns adjacent pairs (2j, 2j+1) of each head, pairs 0-21 by frame, 22-42 by row,
              43-63 by column. vAi's Grid2D turns (d, d + 64), slots 0-31 by the token's grid row and
              32-63 by its column, with no positions buffer. Slots 0-20 take the row pairs, 32-52 the
              column pairs, and 21-31 / 53-63 the frame pairs at frequency 0 (one frame, position 0:
              Wan never turns them). The self-attention q / k rows and norm_q / norm_k weights are
              reordered so Wan pair j lands in its slot; rope.freqs lists the slots' angles.
  Constants   the pooler's query projection, its softmax merge weights, and the action head's
              per-step table step_pos_proj(sinusoid(0..31)) are computed here.
  Unused      blocks 25-29 and Wan's video head (the action reads only blocks 8 / 16 / 24) are dropped,
              with time_embedding / time_projection once the AdaLN constants are folded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
import yaml
from safetensors.torch import save_file

VIDEO = "mixtures.video."


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True, help="config.yaml and checkpoints/weights/*.pt")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args()


# ----------------------------------------------------------------------------- config


def read_config(run_dir: Path) -> dict:
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())["model"]
    adapter, head = cfg["wam_adapter"], cfg["state_fusion_action_expert_config"]
    # The settings this converter and the vAi graph are written for; anything else is a different model.
    expect = {
        "video_backbone_type": (cfg["video_backbone_type"], "wan2_1_t2v"),
        "use_wam_adapter": (adapter["use_wam_adapter"], True),
        "remove_original_action_expert": (adapter["remove_original_action_expert"], True),
        "apply_video_latent_downsample_to_action_branch": (cfg["apply_video_latent_downsample_to_action_branch"], False),
        "token_pooling_type": (head["token_pooling_type"], "learned_query"),
        "token_pooling_merge_dim": (head["token_pooling_merge_dim"], None),
        "feature_sources": (list(head["feature_sources"]), ["adapted"]),
        "layer_feature_sources": (head["layer_feature_sources"], None),
        "video_attention_mask_mode": (cfg["video_dit_config"]["video_attention_mask_mode"], "first_frame_causal"),
    }
    wrong = {k: v for k, (v, e) in expect.items() if v != e}
    if wrong:
        raise SystemExit(f"unsupported Light-WAM settings: {wrong}")
    return {
        # Wan2.1-T2V-1.3B, as lightwam/models/wan22/helpers/loader.py presets it
        "hidden_dim": 1536, "ffn_dim": 8960, "num_heads": 12, "head_dim": 128, "text_dim": 4096,
        "freq_dim": 256, "in_channels": 16, "patch_size": [1, 2, 2], "eps": 1e-6, "rope_theta": 10000.0,
        "proprio_dim": int(cfg["proprio_dim"]),
        "text_len": int(cfg["tokenizer_max_len"]),
        "adapter_layers": [int(i) for i in adapter["adapter_layer_indices"]],
        "adapter_dim": int(adapter["adapter_dim"]),
        "adapter_scale": float(adapter["adapter_scale"]),
        "lora_layers": [int(i) for i in adapter["lora_layer_indices"]],
        "lora_targets": list(adapter["lora_target_modules"]),
        "lora_scale": float(adapter["lora_alpha"]) / float(adapter["lora_rank"]),
        "per_layer_dim": int(head["per_layer_dim"]),
        "trunk_dim": int(head["trunk_dim"]),
        "num_trunk_blocks": int(head["num_trunk_blocks"]),
        "step_pos_dim": int(head["step_pos_dim"]),
        "pool_queries": int(head["token_pooling_num_queries"]),
        "pool_heads": int(head["token_pooling_num_heads"]),
        "action_dim": int(cfg["video_dit_config"]["action_dim"]),
    }


# ----------------------------------------------------------------------------- helpers


def sinusoid(dim: int, positions: torch.Tensor) -> torch.Tensor:
    """sinusoidal_embedding_1d of lightwam/models/wan22/wan_video_dit.py: [cos | sin], computed in fp64."""
    freqs = torch.pow(10000, -torch.arange(dim // 2, dtype=torch.float64).div(dim // 2))
    angles = torch.outer(positions.to(torch.float64), freqs)
    return torch.cat([torch.cos(angles), torch.sin(angles)], dim=1)


def fold_input_affine(w, b, scale, shift):
    """Linear(x * scale + shift) as one Linear: W * scale (columns), W @ shift + b."""
    return w * scale[None, :], w @ shift + b


def fold_output_scale(w, b, gate):
    """gate * Linear(x) as one Linear: rows and bias scaled."""
    return w * gate[:, None], b * gate


def rope_layout(head_dim: int, theta: float):
    """Wan's pair for every vAi Grid2D slot, the slot's angular frequency, and the head-dim permutation.

    Wan (precompute_freqs_cis_3d): frame takes dim - 2 * (dim // 3) dims, row and column dim // 3 each,
    pair i of an axis of d dims at theta^(-2i / d). vAi's Grid2D (rope_mixin.h ropeTurn) turns slot
    s < half / 2 by the token's grid row and the rest by its column. The row half takes the 21 row
    pairs then half the frame pairs, the column half the 21 column pairs then the other frame pairs;
    the frame pairs get frequency 0, as at frame 0 they never turn. slot_axis is the grid axis the
    slot reads (1 row, 2 column). Returns perm with new[k] = old[perm[k]] in a head.
    """
    half = head_dim // 2
    axis_dims = [head_dim - 2 * (head_dim // 3), head_dim // 3, head_dim // 3]   # 44, 42, 42
    axis_pairs = [d // 2 for d in axis_dims]                                      # 22, 21, 21
    starts = [0, axis_pairs[0], axis_pairs[0] + axis_pairs[1]]
    frame = list(range(starts[0], starts[0] + axis_pairs[0]))
    split = half // 2 - axis_pairs[1]                                             # frame pairs on the row half
    assert 0 <= split <= len(frame) and half // 2 - axis_pairs[2] == len(frame) - split, \
        "Wan's axis split does not fit Grid2D's two halves"

    def freq(axis, pair):
        return 1.0 / theta ** (2 * (pair - starts[axis]) / axis_dims[axis])

    slot_pair, slot_axis, freqs = [], [], []
    for grid_axis, own, frames in ((1, 1, frame[:split]), (2, 2, frame[split:])):
        for pair in range(starts[own], starts[own] + axis_pairs[own]):
            slot_pair.append(pair), slot_axis.append(grid_axis), freqs.append(freq(own, pair))
        for pair in frames:
            slot_pair.append(pair), slot_axis.append(grid_axis), freqs.append(0.0)
    assert sorted(slot_pair) == list(range(half))

    perm = [0] * head_dim
    for slot, pair in enumerate(slot_pair):
        perm[slot] = 2 * pair             # real part
        perm[slot + half] = 2 * pair + 1  # imaginary part
    return {
        "pos_type": "grid2d", "tile_size": 1,
        "slot_pair": slot_pair, "slot_axis": slot_axis,
        "freqs": torch.tensor(freqs, dtype=torch.float64), "perm": perm,
    }


# ----------------------------------------------------------------------------- conversion


def convert(payload: dict, cfg: dict) -> tuple[dict[str, torch.Tensor], dict]:
    mot = {k[len(VIDEO):]: v.to(torch.float64) for k, v in payload["mot"].items() if k.startswith(VIDEO)}
    head = {k: v.to(torch.float64) for k, v in payload["state_fusion_action_expert"].items()}
    proprio = {k: v.to(torch.float64) for k, v in payload["proprio_encoder"].items()}
    out: dict[str, torch.Tensor] = {}
    D, H, Dh = cfg["hidden_dim"], cfg["num_heads"], cfg["head_dim"]

    def linear(prefix, lora=None):
        """A Linear's weight and bias, its LoRA merged when it has one."""
        w, b = mot[f"{prefix}.weight"].clone(), mot[f"{prefix}.bias"].clone()
        if lora is not None and f"{lora}.down_proj.weight" in mot:
            w += cfg["lora_scale"] * (mot[f"{lora}.up_proj.weight"] @ mot[f"{lora}.down_proj.weight"])
        return w, b

    def put(name, w, b=None):
        out[f"{name}.weight" if b is not None else name] = w
        if b is not None:
            out[f"{name}.bias"] = b

    # --- context: [text (L, 4096) | proprio token] -> text_embedding -> (L + 1, D)
    put("context.proprio", proprio["weight"], proprio["bias"])
    put("context.text_embedding.0", mot["text_embedding.0.weight"], mot["text_embedding.0.bias"])
    put("context.text_embedding.2", mot["text_embedding.2.weight"], mot["text_embedding.2.bias"])

    # --- patch embedding: Conv3d (1, 2, 2) on one frame is a Conv2d 2x2, stride 2
    put("patch_embed", mot["patch_embedding.weight"][:, :, 0], mot["patch_embedding.bias"])

    # --- the constant AdaLN of timestep 0: time_projection(time_embedding(sinusoid(0)))
    t = sinusoid(cfg["freq_dim"], torch.zeros(1))
    t = t @ mot["time_embedding.0.weight"].T + mot["time_embedding.0.bias"]
    t = torch.nn.functional.silu(t) @ mot["time_embedding.2.weight"].T + mot["time_embedding.2.bias"]
    t_mod = (torch.nn.functional.silu(t) @ mot["time_projection.1.weight"].T + mot["time_projection.1.bias"]).view(6, D)

    rope = rope_layout(Dh, cfg["rope_theta"])
    perm = torch.tensor([h * Dh + p for h in range(H) for p in rope["perm"]])
    out["rope.freqs"] = rope["freqs"]

    num_blocks = max(cfg["adapter_layers"]) + 1
    peaks = {}
    for i in range(num_blocks):
        blk, dst = f"blocks.{i}", f"blocks.{i}"
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mot[f"{blk}.modulation"][0] + t_mod

        # self-attention: norm1 (no affine) * (1 + scale_msa) + shift_msa feeds q, k, v
        for name in "qkv":
            w, b = linear(f"{blk}.self_attn.{name}", f"{blk}.self_attn.lora_{name}")
            w, b = fold_input_affine(w, b, 1 + scale_msa, shift_msa)
            if name in "qk":
                w, b = w[perm], b[perm]
            put(f"{dst}.self_attn.{name}", w, b)
        put(f"{dst}.self_attn.norm_q", mot[f"{blk}.self_attn.norm_q.weight"][perm])
        put(f"{dst}.self_attn.norm_k", mot[f"{blk}.self_attn.norm_k.weight"][perm])
        w, b = linear(f"{blk}.self_attn.o", f"{blk}.self_attn.lora_o")
        put(f"{dst}.self_attn.o", *fold_output_scale(w, b, gate_msa))

        # cross-attention: norm3's affine feeds q alone; k, v read the context; no gate
        w, b = linear(f"{blk}.cross_attn.q", f"{blk}.cross_attn.lora_q")
        put(f"{dst}.cross_attn.q", *fold_input_affine(w, b, mot[f"{blk}.norm3.weight"], mot[f"{blk}.norm3.bias"]))
        for name in "kvo":
            put(f"{dst}.cross_attn.{name}", *linear(f"{blk}.cross_attn.{name}", f"{blk}.cross_attn.lora_{name}"))
        put(f"{dst}.cross_attn.norm_q", mot[f"{blk}.cross_attn.norm_q.weight"])
        put(f"{dst}.cross_attn.norm_k", mot[f"{blk}.cross_attn.norm_k.weight"])

        # FFN: norm2 (no affine) * (1 + scale_mlp) + shift_mlp -> ffn.0 -> GELU tanh -> ffn.2 * gate_mlp
        w, b = linear(f"{blk}.ffn.0", f"{blk}.ffn_lora_in")
        put(f"{dst}.ffn.0", *fold_input_affine(w, b, 1 + scale_mlp, shift_mlp))
        w, b = linear(f"{blk}.ffn.2", f"{blk}.ffn_lora_out")
        put(f"{dst}.ffn.2", *fold_output_scale(w, b, gate_mlp))
        peaks[i] = float(max((1 + scale_msa).abs().max(), (1 + scale_mlp).abs().max()))

    # --- adapters after blocks 8 / 16 / 24: x + scale * up(GELU_tanh(down(LN(x))))
    for i in cfg["adapter_layers"]:
        a = f"wam_adapters.{i}"
        w, b = fold_input_affine(mot[f"{a}.down_proj.weight"], mot[f"{a}.down_proj.bias"],
                                 mot[f"{a}.norm.weight"], mot[f"{a}.norm.bias"])
        put(f"adapters.{i}.down", w, b)
        put(f"adapters.{i}.up", *fold_output_scale(mot[f"{a}.up_proj.weight"], mot[f"{a}.up_proj.bias"],
                                                   torch.full((D,), cfg["adapter_scale"], dtype=torch.float64)))

    # --- action head, per fusion layer: learned-query pooling of the adapted tokens, then a compressor
    for li in range(len(cfg["adapter_layers"])):
        p, dst = f"layer_poolers.{li}.adapted", f"head.layers.{li}"
        w_in, b_in = head[f"{p}.attn.in_proj_weight"], head[f"{p}.attn.in_proj_bias"]
        (wq, wk, wv), (bq, bk, bv) = w_in.split(D), b_in.split(D)
        gamma, beta = head[f"{p}.token_norm.weight"], head[f"{p}.token_norm.bias"]
        put(f"{dst}.pool.q", head[f"{p}.query_tokens"] @ wq.T + bq)                # constant queries [Q, D]
        put(f"{dst}.pool.k", *fold_input_affine(wk, bk, gamma, beta))               # token_norm folded
        put(f"{dst}.pool.v", *fold_input_affine(wv, bv, gamma, beta))
        put(f"{dst}.pool.o", head[f"{p}.attn.out_proj.weight"], head[f"{p}.attn.out_proj.bias"])
        put(f"{dst}.pool.merge", torch.softmax(head[f"{p}.query_merge_logits"], dim=0))
        put(f"{dst}.pool.out_norm", head[f"{p}.output_norm.weight"], head[f"{p}.output_norm.bias"])
        c = f"layer_compressors.{li}"
        put(f"{dst}.compress.fc1", *fold_input_affine(head[f"{c}.fc1.weight"], head[f"{c}.fc1.bias"],
                                                      head[f"{c}.norm.weight"], head[f"{c}.norm.bias"]))
        put(f"{dst}.compress.fc2", head[f"{c}.fc2.weight"], head[f"{c}.fc2.bias"])

    put("head.fused_proj", *fold_input_affine(head["fused_proj.weight"], head["fused_proj.bias"],
                                              head["fused_norm.weight"], head["fused_norm.bias"]))
    for ti in range(cfg["num_trunk_blocks"]):
        t_ = f"trunk.{ti}"
        put(f"head.trunk.{ti}.fc1", *fold_input_affine(head[f"{t_}.fc1.weight"], head[f"{t_}.fc1.bias"],
                                                       head[f"{t_}.norm.weight"], head[f"{t_}.norm.bias"]))
        put(f"head.trunk.{ti}.fc2", head[f"{t_}.fc2.weight"], head[f"{t_}.fc2.bias"])

    # step_pos_proj(sinusoid(0..31)) depends on nothing the model sees: one table [T, trunk_dim]
    horizon = 32
    s = sinusoid(cfg["step_pos_dim"], torch.arange(horizon))
    s = torch.nn.functional.layer_norm(s, (cfg["step_pos_dim"],), head["step_pos_proj.0.weight"],
                                       head["step_pos_proj.0.bias"], eps=1e-5)
    s = torch.nn.functional.gelu(s @ head["step_pos_proj.1.weight"].T + head["step_pos_proj.1.bias"], approximate="tanh")
    out["head.step_table"] = s @ head["step_pos_proj.3.weight"].T + head["step_pos_proj.3.bias"]

    put("head.output.0", *fold_input_affine(head["output.0.weight"], head["output.0.bias"],
                                            head["output_norm.weight"], head["output_norm.bias"]))
    put("head.output.2", head["output.2.weight"], head["output.2.bias"])

    out = {k: v.to(torch.float32).contiguous() for k, v in out.items()}
    layout = {
        "num_blocks": num_blocks,
        "action_horizon": horizon,
        "token_grid": [1, 14, 28],
        "rope": {**{k: rope[k] for k in ("pos_type", "tile_size", "slot_pair", "slot_axis")}, "grid_width": 28},
        "one_plus_scale_max": peaks,
    }
    return out, layout


def main():
    args = parse_args()
    cfg = read_config(args.run_dir)
    ckpts = sorted((args.run_dir / "checkpoints/weights").glob("*.pt"))
    if len(ckpts) != 1:
        raise SystemExit(f"expected one checkpoint under {args.run_dir}, found {ckpts}")
    payload = torch.load(ckpts[0], map_location="cpu", weights_only=True)

    tensors, layout = convert(payload, cfg)

    sha = hashlib.sha256()
    with open(ckpts[0], "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            sha.update(block)
    meta = {
        "source": {"checkpoint": ckpts[0].name, "sha256": sha.hexdigest(), "step": payload.get("step")},
        "model": cfg,
        "layout": layout,
        "conventions": {
            "linear": "weight [out, in], y = x W^T + b",
            "block": ("x += self_attn.o(attn(rope(rms(q) * norm_q), rope(rms(k) * norm_k), v)), q/k/v of LN(x); "
                      "x += cross_attn.o(attn(rms(q) * norm_q, rms(k) * norm_k, v)), q of LN(x), k/v of the context; "
                      "x += ffn.2(gelu_tanh(ffn.0(LN(x)))). LN: no affine, eps 1e-6; RMSNorm over all 1536 dims, eps 1e-6"),
            "adapter": "x += up(gelu_tanh(down(LN(x)))), LN no affine eps 1e-6, after blocks listed in adapter_layers",
            "rope": ("self-attention q, k only; vAi Grid2D, grid width 28, tile size 1: slot d turns (d, d + 64) of "
                     "each head by freqs[d] times token n's row n // 28 (d < 32) or column n % 28 (d >= 32)"),
            "patch_embed": "Conv2d weight [1536, 16, 2, 2], stride 2, on latent [16, 28, 56]; tokens in (row, column) order",
            "context": "text [L, 4096] then proprio [1, 4096] = context.proprio(state); text_embedding.0 -> gelu_tanh -> .2",
            "head": ("per layer: K, V = pool.k / pool.v of LN(adapted) (no affine, eps 1e-5); attention of the "
                     "constant pool.q [16, 1536], 8 heads of 192; o = pool.merge @ attn; pooled = LN(pool.o(o)) with "
                     "pool.out_norm affine, eps 1e-5; compressed = compress.fc2(gelu_tanh(compress.fc1(LN(pooled)))); "
                     "s = fused_proj(LN(cat(compressed)));  s += trunk.fc2(gelu_tanh(trunk.fc1(LN(s)))); "
                     "action = output.2(gelu_tanh(output.0(LN(s + step_table)))). Head LN eps 1e-5, no affine unless named"),
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.out / "model.safetensors"), metadata={"lightwam": json.dumps(meta["source"])})
    (args.out / "config.json").write_text(json.dumps(meta, indent=1))
    params = sum(t.numel() for t in tensors.values())
    print(f"{args.out}: {len(tensors)} tensors, {params / 1e9:.3f}B values, "
          f"max |w| {max(float(t.abs().max()) for k, t in tensors.items() if k.endswith('weight')):.2f}")


if __name__ == "__main__":
    main()
