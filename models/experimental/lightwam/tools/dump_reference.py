"""Run the original Light-WAM in PyTorch and dump every intermediate the vAi port is checked against.

The model, processor and normalizer are the original repository's own code; only the observation
loading and the hooks are written here, so the dump is the reference by construction.

Run it with the original repository's environment:

    ~/Documents/Light-WAM/.venv/bin/python models/experimental/lightwam/tools/dump_reference.py \
        --obs obs/ep000_f0000.npz --dtype fp32 --out dumps/

Each run writes <out>/<obs name>_<dtype>/:
    tensors.safetensors   every captured tensor, fp32 on the CPU
    stats.json            per tensor: shape, max |x|, mean |x|, rms; plus the run's inputs and versions
    weight_stats.json     (fp32 only) per block: the largest weights after LoRA merging and AdaLN folding

An observation .npz holds what the LIBERO evaluation feeds the model, in the dataset's orientation
(already turned 180 degrees, as get_libero_image() leaves it):
    image        uint8 [H, W, 3]   agentview
    wrist_image  uint8 [H, W, 3]   eye-in-hand
    state        float32 [8]       eef_pos(3), axis-angle(3), gripper_qpos(2), before normalization
    task         str               the LIBERO task description, without the prompt template
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

FP16_MAX = 65504.0
ACTION_HORIZON = 32
FUSION_LAYERS = (8, 16, 24)
DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


def parse_args():
    root = Path.home() / "Documents" / "Light-WAM"
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lightwam-root", type=Path, default=root, help="the original repository")
    p.add_argument("--run-dir", type=Path, default=root / "checkpoints/lightwam/lightwam_libero_10",
                   help="released run: config.yaml, dataset_stats.json, checkpoints/weights/*.pt")
    p.add_argument("--text-cache", type=Path, default=root / "data/text_embeds_cache/libero")
    p.add_argument("--obs", type=Path, nargs="+", help="observation .npz files")
    p.add_argument("--synthetic", action="store_true", help="a fixed random observation, for a smoke test")
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--check-truncation", action="store_true",
                   help="also run with blocks 25-29 removed and report whether the action changes")
    p.add_argument("--check-repeat", action="store_true",
                   help="also run the same input again and report whether the action is bit-identical")
    return p.parse_args()


# ----------------------------------------------------------------------------- model and processor


def build_model_and_processor(args):
    from hydra.utils import instantiate
    from lightwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
    from lightwam.utils.config_compat import load_compatible_omegaconf

    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(args.lightwam_root / "checkpoints")
    os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"   # every file is local; never fetch

    cfg = load_compatible_omegaconf(str(args.run_dir / "config.yaml"))
    cfg.model.load_text_encoder = False               # the context comes from the released text cache
    cfg.model.skip_dit_load_from_pretrain = False     # Wan weights first, then the checkpoint over them

    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    model = instantiate(cfg.model, model_dtype=dtype, device=args.device)

    ckpts = sorted((args.run_dir / "checkpoints/weights").glob("*.pt"))
    if len(ckpts) != 1:
        raise SystemExit(f"expected one checkpoint under {args.run_dir}, found {ckpts}")
    coverage = checkpoint_coverage(model, ckpts[0])
    model.load_checkpoint(str(ckpts[0]))
    model.eval()

    processor = instantiate(cfg.data.train.processor)
    processor.eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(args.run_dir / "dataset_stats.json")))
    return cfg, model, processor, ckpts[0], coverage


def checkpoint_coverage(model, ckpt_path):
    """Which of the video expert's weights the checkpoint carries, and whether the frozen ones moved.

    The weight converter needs to know whether the checkpoint alone is enough or the Wan file is too.
    """
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    mot = payload.get("mot", {})
    model_state = model.mot.state_dict()
    missing = sorted(k for k in model_state if k not in mot)
    differs = []
    for k, v in mot.items():
        if k in model_state and model_state[k].shape == v.shape:
            if not torch.equal(model_state[k].detach().cpu().to(v.dtype), v):
                differs.append(k)
    return {
        "checkpoint_keys": {k: len(v) if isinstance(v, dict) else str(type(v)) for k, v in payload.items()},
        "checkpoint_dtypes": sorted({str(v.dtype) for v in mot.values() if torch.is_tensor(v)}),
        "mot_missing_from_checkpoint": missing[:50],
        "mot_missing_count": len(missing),
        "mot_differs_from_wan_count": len(differs),
        "mot_differs_from_wan_sample": differs[:50],
    }


# ----------------------------------------------------------------------------- inputs


def load_observation(path: Path | None):
    if path is None:
        g = np.random.default_rng(0)
        return {
            "name": "synthetic",
            "image": g.integers(0, 256, (256, 256, 3), dtype=np.uint8),
            "wrist_image": g.integers(0, 256, (256, 256, 3), dtype=np.uint8),
            "state": np.array([-0.05, 0.0, 1.1, 3.1, 0.0, 0.0, 0.03, -0.03], dtype=np.float32),
            "task": "put both the alphabet soup and the tomato sauce in the basket",
        }
    with np.load(path, allow_pickle=False) as z:
        return {
            "name": path.stem,
            "image": z["image"],
            "wrist_image": z["wrist_image"],
            "state": z["state"].astype(np.float32),
            "task": str(z["task"]),
        }


def build_image(obs, cfg, processor):
    """_build_eval_image_tensor_like_training() of experiments/libero/eval_libero_single.py."""
    from lightwam.datasets.dataset_utils import CenterCrop, Normalize, ResizeSmallestSideAspectPreserving

    height, width = (int(v) for v in cfg.data.train.video_size)
    batch = {}
    for meta in processor.shape_meta["images"][: int(processor.num_output_cameras)]:
        batch[meta["key"]] = torch.as_tensor(obs[meta["key"]], dtype=torch.uint8).permute(2, 0, 1).unsqueeze(0)
    pixel_values = processor.build_pixel_values_from_episode_images({"images": batch})
    assert cfg.data.train.get("concat_multi_camera", "horizontal") == "horizontal"
    video = torch.cat([pixel_values[i] for i in range(pixel_values.shape[0])], dim=-1)
    video = ResizeSmallestSideAspectPreserving(args={"img_w": width, "img_h": height})(video)
    video = CenterCrop(args={"img_w": width, "img_h": height})(video)
    video = Normalize(args={"mean": 0.5, "std": 0.5})(video)
    assert tuple(video.shape) == (1, 3, height, width), video.shape
    return video


def build_proprio(obs, processor):
    """_normalize_proprio() of experiments/libero/eval_libero_single.py."""
    key = processor.shape_meta["state"][0]["key"]
    batch = {"state": {key: torch.as_tensor(obs["state"], dtype=torch.float32).unsqueeze(0)}}
    batch = processor.action_state_transform(batch)
    batch = processor.normalizer.forward(batch)
    return batch["state"][key]


def load_context(task: str, text_cache: Path):
    """RobotVideoDataset._get_cached_text_context() and the zeroing __getitem__ applies after it."""
    prompt = DEFAULT_PROMPT.format(task=task)
    hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    hits = sorted(text_cache.glob(f"{hashed}.t5_len*.pt"))
    if len(hits) != 1:
        raise SystemExit(f"no single text cache entry for prompt {prompt!r} ({hashed}): {hits}")
    payload = torch.load(hits[0], map_location="cpu", weights_only=True)
    context, mask = payload["context"].float(), payload["mask"].bool()
    text_len = int(mask.sum())
    # Zero the padding and then attend to all of it, as RobotVideoDataset.__getitem__ and
    # LightWAM.encode_prompt both do: the model trained and evaluates with an all-ones mask.
    context[~mask] = 0.0
    mask = torch.ones_like(mask)
    return prompt, hits[0], context, mask, text_len


def postprocess_action(action, processor, binarize=True):
    """_denormalize_action() and the gripper handling of experiments/libero/eval_libero_single.py."""
    key = processor.shape_meta["action"][0]["key"]
    denorm = processor.normalizer.normalizers["action"][key].backward(action.float().cpu().unsqueeze(0))[0]
    executed = denorm.clone()
    executed[..., -1] = executed[..., -1] * 2 - 1
    executed[..., -1] = executed[..., -1] * -1.0
    if binarize:
        executed[..., -1] = torch.sign(executed[..., -1])
    return denorm, executed


# ----------------------------------------------------------------------------- capture


class Recorder:
    def __init__(self):
        self.tensors: dict[str, torch.Tensor] = {}

    def put(self, name, value):
        if torch.is_complex(value):
            value = torch.view_as_real(value)
        self.tensors[name] = value.detach().to(device="cpu", dtype=torch.float32).contiguous()

    def stats(self):
        out = {}
        for name, t in self.tensors.items():
            a = t.abs()
            out[name] = {
                "shape": list(t.shape),
                "max_abs": float(a.max()) if t.numel() else 0.0,
                "mean_abs": float(a.mean()) if t.numel() else 0.0,
                "rms": float(t.pow(2).mean().sqrt()) if t.numel() else 0.0,
                "finite": bool(torch.isfinite(t).all()),
            }
        return out


def first(x):
    return x[0] if isinstance(x, (tuple, list)) else x


def done(*_):
    """A forward hook's return value replaces the module's output unless it is None: record, return None."""
    return None


@contextlib.contextmanager
def capture(model, rec: Recorder):
    """Hooks and wrappers on the original modules; everything is restored on exit."""
    from lightwam.models.wan22 import wan_video_dit

    handles, restores = [], []
    dit = model.video_expert
    head = model.state_fusion_action_expert

    def hook(name, take=first):
        return lambda _m, _i, o: rec.put(name, take(o))

    def wrap(obj, attr, after):
        original = getattr(obj, attr)

        def wrapped(*a, **k):
            out = original(*a, **k)
            after(out, *a, **k)
            return out

        setattr(obj, attr, wrapped)
        restores.append(lambda: setattr(obj, attr, original))

    # inputs and context
    wrap(model, "_encode_input_image_latents_tensor", lambda out, **k: (rec.put("input.image", k["input_image"]),
                                                                       rec.put("vae.latent", out)))
    wrap(model, "_append_proprio_to_context", lambda out, **k: (rec.put("input.context_text", k["context"]),
                                                                rec.put("input.proprio", k["proprio"]),
                                                                rec.put("context.raw_with_proprio", out[0]),
                                                                rec.put("context.mask", out[1])))
    handles.append(model.proprio_encoder.register_forward_hook(hook("context.proprio_token")))

    def after_pre_dit(out, *a, **k):
        rec.put("dit.patch_embed", out["tokens"])
        rec.put("dit.context", out["context"])
        rec.put("dit.context_mask", out["context_mask"][:, :1])   # identical for every query row
        t_mod = out["t_mod"]                                      # [B, S, 6, D], one value for all tokens
        assert torch.equal(t_mod, t_mod[:, :1].expand_as(t_mod)), "t_mod varies across tokens"
        rec.put("dit.t_mod", t_mod[:, 0])
        rec.put("dit.t", out["t"][:, 0])
        rec.put("dit.rope_freqs", out["freqs"][:, 0])             # complex [S, 64] as [S, 64, 2]

    wrap(dit, "pre_dit", after_pre_dit)

    def after_mask(out, *a, **k):
        rec.put("dit.self_attn_mask", out)

    wrap(dit, "build_video_to_video_mask", after_mask)

    # every block's output, the adapters, and block 0 op by op
    for i, block in enumerate(dit.blocks):
        handles.append(block.register_forward_hook(hook(f"dit.block{i:02d}.out")))
    for key, adapter in dit.wam_adapters.items():
        i = int(key)
        handles.append(adapter.register_forward_hook(
            lambda _m, _i, o, i=i: done(rec.put(f"dit.adapter{i:02d}.out", o[0]), rec.put(f"dit.adapter{i:02d}.delta", o[1]))))
        handles.append(adapter.norm.register_forward_hook(hook(f"dit.adapter{i:02d}.norm")))

    b0 = dit.blocks[0]
    for name, mod in {
        "norm1": b0.norm1, "norm2": b0.norm2, "norm3": b0.norm3,
        "self_attn": b0.self_attn, "self_attn.q": b0.self_attn.q, "self_attn.k": b0.self_attn.k,
        "self_attn.v": b0.self_attn.v, "self_attn.norm_q": b0.self_attn.norm_q,
        "self_attn.norm_k": b0.self_attn.norm_k, "self_attn.o": b0.self_attn.o,
        "cross_attn": b0.cross_attn, "cross_attn.q": b0.cross_attn.q, "cross_attn.k": b0.cross_attn.k,
        "cross_attn.v": b0.cross_attn.v, "cross_attn.norm_q": b0.cross_attn.norm_q,
        "cross_attn.norm_k": b0.cross_attn.norm_k,
        "ffn.0": b0.ffn[0], "ffn.1": b0.ffn[1], "ffn.2": b0.ffn[2],
    }.items():
        handles.append(mod.register_forward_hook(hook(f"dit.block00.{name}")))
    handles.append(b0.self_attn.register_forward_hook(
        lambda m, i, o: rec.put("dit.block00.self_attn.in", i[0])))   # norm1 output after modulate
    handles.append(b0.ffn[0].register_forward_hook(
        lambda m, i, o: rec.put("dit.block00.ffn.in", i[0])))         # norm2 output after modulate

    # RoPE: the first two calls are block 0's q and k
    rope_calls = {"n": 0}
    original_rope = wan_video_dit.rope_apply

    def rope_apply(x, freqs, num_heads):
        out = original_rope(x, freqs, num_heads)
        if rope_calls["n"] < 2:
            rec.put(f"dit.block00.self_attn.{'qk'[rope_calls['n']]}_rope", out)
        rope_calls["n"] += 1
        return out

    wan_video_dit.rope_apply = rope_apply
    restores.append(lambda: setattr(wan_video_dit, "rope_apply", original_rope))

    # action head
    for li, poolers in enumerate(head.layer_poolers):
        for src, pooler in poolers.items():
            p = f"head.layer{li}.{src}"
            handles.append(pooler.token_norm.register_forward_hook(hook(f"{p}.pool.token_norm")))
            handles.append(pooler.attn.register_forward_hook(hook(f"{p}.pool.attn")))
            handles.append(pooler.register_forward_hook(hook(f"{p}.pool.out")))
    for li, comp in enumerate(head.layer_compressors):
        handles.append(comp.register_forward_hook(hook(f"head.layer{li}.compressed")))
    handles.append(head.fused_norm.register_forward_hook(
        lambda m, i, o: done(rec.put("head.fused_in", i[0]), rec.put("head.fused_norm", o))))
    handles.append(head.fused_proj.register_forward_hook(hook("head.fused_proj")))
    for ti, blk in enumerate(head.trunk):
        handles.append(blk.register_forward_hook(hook(f"head.trunk{ti}")))
    handles.append(head.step_pos_proj.register_forward_hook(hook("head.step_pos")))
    handles.append(head.output_norm.register_forward_hook(
        lambda m, i, o: done(rec.put("head.step_tokens", i[0]), rec.put("head.output_norm", o))))
    handles.append(head.output.register_forward_hook(hook("head.action")))

    try:
        yield
    finally:
        for h in handles:
            h.remove()
        for r in reversed(restores):
            r()


# ----------------------------------------------------------------------------- weights


@torch.no_grad()
def weight_stats(model, t_mod):
    """Per block, the largest weight once LoRA is merged and AdaLN folded, as the vAi converter will.

    t_mod is the constant [6, D] the observation frame's timestep 0 gives every token.
    """
    dit = model.video_expert
    out = {"fp16_max": FP16_MAX, "blocks": {}}

    def merged(linear, lora):
        w = linear.weight.float()
        if lora is not None:
            w = w + lora.scale * (lora.up_proj.weight.float() @ lora.down_proj.weight.float())
        return w, linear.bias.float()

    for i, b in enumerate(dit.blocks):
        e = (b.modulation.float() + t_mod.float().unsqueeze(0))[0]      # [6, D]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = e
        sa, ca = b.self_attn, b.cross_attn
        wq, bq = merged(sa.q, sa.lora_q)
        wk, bk = merged(sa.k, sa.lora_k)
        wv, bv = merged(sa.v, sa.lora_v)
        wo, bo = merged(sa.o, sa.lora_o)
        w0, b0_ = merged(b.ffn[0], b.ffn_lora_in)
        w2, b2 = merged(b.ffn[2], b.ffn_lora_out)
        # LN(x)(1+scale)+shift -> W: W diag(1+scale), W shift + b.  gate folds into the output rows.
        folded = {
            "self_attn.q": (wq * (1 + scale_msa), wq @ shift_msa + bq),
            "self_attn.k": (wk * (1 + scale_msa), wk @ shift_msa + bk),
            "self_attn.v": (wv * (1 + scale_msa), wv @ shift_msa + bv),
            "self_attn.o": (wo * gate_msa[:, None], bo * gate_msa),
            "ffn.0": (w0 * (1 + scale_mlp), w0 @ shift_mlp + b0_),
            "ffn.2": (w2 * gate_mlp[:, None], b2 * gate_mlp),
        }
        stats = {name: {"w_max": float(w.abs().max()), "b_max": float(bb.abs().max())}
                 for name, (w, bb) in folded.items()}
        for name, (lin, lora) in {"cross_attn.q": (ca.q, ca.lora_q), "cross_attn.k": (ca.k, ca.lora_k),
                                  "cross_attn.v": (ca.v, ca.lora_v), "cross_attn.o": (ca.o, ca.lora_o)}.items():
            w, bb = merged(lin, lora)
            stats[name] = {"w_max": float(w.abs().max()), "b_max": float(bb.abs().max())}
        stats["modulation"] = {
            "one_plus_scale_max": float(torch.maximum((1 + scale_msa).abs().max(), (1 + scale_mlp).abs().max())),
            "shift_max": float(torch.maximum(shift_msa.abs().max(), shift_mlp.abs().max())),
            "gate_max": float(torch.maximum(gate_msa.abs().max(), gate_mlp.abs().max())),
        }
        out["blocks"][f"{i:02d}"] = stats
    out["overall_w_max"] = max(s["w_max"] for blk in out["blocks"].values() for k, s in blk.items() if "w_max" in s)
    out["overall_b_max"] = max(s["b_max"] for blk in out["blocks"].values() for k, s in blk.items() if "b_max" in s)
    return out


# ----------------------------------------------------------------------------- run


def run_one(args, cfg, model, processor, obs):
    from safetensors.torch import save_file

    rec = Recorder()
    image = build_image(obs, cfg, processor)
    proprio = build_proprio(obs, processor)
    prompt, cache_path, context, mask, text_len = load_context(obs["task"], args.text_cache)

    with torch.no_grad(), capture(model, rec):
        pred = model.infer_action(
            prompt=None, input_image=image, action_horizon=ACTION_HORIZON, proprio=proprio,
            context=context, context_mask=mask,
        )
    action = pred["action"]
    denorm, executed = postprocess_action(action, processor)
    rec.put("output.action_normalized", action)
    rec.put("output.action_denormalized", denorm)
    rec.put("output.action_executed", executed)

    meta = {
        "observation": obs["name"],
        "task": obs["task"],
        "prompt": prompt,
        "text_cache": str(cache_path),
        "text_tokens": text_len,
        "state_raw": obs["state"].tolist(),
        "dtype": args.dtype,
    }

    if args.check_repeat:
        with torch.no_grad():
            again = model.infer_action(
                prompt=None, input_image=image, action_horizon=ACTION_HORIZON, proprio=proprio,
                context=context, context_mask=mask,
            )["action"]
        meta["repeat_check"] = {
            "bit_identical": bool(torch.equal(again, action)),
            "max_abs_diff": float((again - action).abs().max()),
        }

    if args.check_truncation:
        blocks = model.video_expert.blocks
        model.video_expert.blocks = torch.nn.ModuleList(list(blocks)[: max(FUSION_LAYERS) + 1])
        try:
            with torch.no_grad():
                truncated = model.infer_action(
                    prompt=None, input_image=image, action_horizon=ACTION_HORIZON, proprio=proprio,
                    context=context, context_mask=mask,
                )["action"]
        finally:
            model.video_expert.blocks = blocks
        meta["truncation_check"] = {
            "blocks_kept": max(FUSION_LAYERS) + 1,
            "bit_identical": bool(torch.equal(truncated, action)),
            "max_abs_diff": float((truncated - action).abs().max()),
        }

    stats = rec.stats()
    over = {k: v["max_abs"] for k, v in stats.items() if v["max_abs"] > FP16_MAX or not v["finite"]}
    stream = {k: v["max_abs"] for k, v in stats.items() if k.endswith(".out") and k.startswith("dit.")}

    run_dir = args.out / f"{obs['name']}_{args.dtype}"
    run_dir.mkdir(parents=True, exist_ok=True)
    save_file(rec.tensors, str(run_dir / "tensors.safetensors"))
    summary = {
        **meta,
        "residual_stream_max_abs": stream,
        "residual_stream_peak": max(stream.values()),
        "fp16_overflow": over,
        "tensors": stats,
    }
    if args.dtype == "fp32":
        summary_w = weight_stats(model, rec.tensors["dit.t_mod"][0].to(args.device))
        (run_dir / "weight_stats.json").write_text(json.dumps(summary_w, indent=1))
    return run_dir, summary


def versions(args):
    def git(path):
        try:
            return subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
                                  capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return None

    return {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "lightwam_commit": git(args.lightwam_root),
        "python": sys.version.split()[0],
    }


def main():
    args = parse_args()
    if not args.obs and not args.synthetic:
        raise SystemExit("give --obs files or --synthetic")

    # An fp32 reference must not run on TF32: PyTorch leaves it on for cuDNN convolutions by default.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    # Attention on the math backend alone. On the RTX 5090 (sm_120) with torch 2.7.1 the memory-efficient
    # SDPA kernel returned different values for the same input from run to run, wrong in 8-token tiles
    # (0.3 off in block 0's cross-attention); the math backend is bit-identical across runs.
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

    cfg, model, processor, ckpt, coverage = build_model_and_processor(args)
    env = {**versions(args), "sdpa_backend": "math", "tf32": False,
           "checkpoint": str(ckpt), "checkpoint_coverage": coverage}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"environment_{args.dtype}.json").write_text(json.dumps(env, indent=1))

    observations = [load_observation(None)] if args.synthetic else [load_observation(p) for p in args.obs]
    for obs in observations:
        run_dir, summary = run_one(args, cfg, model, processor, obs)
        summary["environment"] = env
        (run_dir / "stats.json").write_text(json.dumps(summary, indent=1))
        peak = summary["residual_stream_peak"]
        print(f"{run_dir}: action[0]={summary['tensors']['output.action_executed']['shape']} "
              f"stream peak={peak:.1f} ({peak / FP16_MAX:.1%} of fp16) overflow={list(summary['fp16_overflow'])}"
              + (f" repeat={summary['repeat_check']}" if "repeat_check" in summary else "")
              + (f" truncation={summary['truncation_check']}" if "truncation_check" in summary else ""))


if __name__ == "__main__":
    main()
