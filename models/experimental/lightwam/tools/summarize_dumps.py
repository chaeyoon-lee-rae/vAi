"""Summarize dump_reference.py runs: fp32 vs bf16, activation peaks, and the action against the dataset.

    ~/Documents/Light-WAM/.venv/bin/python models/experimental/lightwam/tools/summarize_dumps.py \
        --dumps dumps/libero_10 --obs obs/libero_10 [--json summary.json]

For every observation with both <name>_fp32 and <name>_bf16 runs:
  - per stage, how far bf16 is from fp32 (the floor for the vAi tolerance: the model itself was
    trained and is evaluated in bf16, so a port closer than this is as close as the original gets);
  - the largest |x| of the residual stream and of every captured tensor (the fp16 question);
  - the executed action against the dataset's next actions (the reference does the task at all).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

FP16_MAX = 65504.0
STAGES = [
    "vae.latent", "dit.context", "dit.patch_embed", "dit.block00.out", "dit.block08.out", "dit.adapter08.out",
    "dit.block16.out", "dit.adapter16.out", "dit.block24.out", "dit.adapter24.out",
    "head.layer0.adapted.pool.out", "head.layer1.adapted.pool.out", "head.layer2.adapted.pool.out",
    "head.fused_proj", "head.trunk0", "output.action_normalized",
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dumps", type=Path, required=True)
    p.add_argument("--obs", type=Path, help="the observation .npz files, for the dataset's actions")
    p.add_argument("--json", type=Path)
    return p.parse_args()


def diff(a: torch.Tensor, ref: torch.Tensor) -> dict:
    d = (a - ref).abs()
    return {
        "rel": float(d.max() / ref.abs().max().clamp_min(1e-12)),
        "max_abs": float(d.max()),
        "cos": float(F.cosine_similarity(a.flatten(), ref.flatten(), dim=0)),
    }


def main():
    args = parse_args()
    names = sorted(p.name[: -len("_fp32")] for p in args.dumps.glob("*_fp32") if (args.dumps / f"{p.name[:-5]}_bf16").is_dir())
    if not names:
        raise SystemExit(f"no <name>_fp32 / <name>_bf16 pairs under {args.dumps}")

    per_obs, bf16_rows = {}, {s: [] for s in STAGES}
    for name in names:
        f32 = load_file(str(args.dumps / f"{name}_fp32/tensors.safetensors"))
        b16 = load_file(str(args.dumps / f"{name}_bf16/tensors.safetensors"))
        stats = json.loads((args.dumps / f"{name}_fp32/stats.json").read_text())
        row = {
            "task": stats["task"],
            "stream_peak": stats["residual_stream_peak"],
            "tensor_peak": max((v["max_abs"], k) for k, v in stats["tensors"].items() if not k.startswith("dit.rope")),
            "repeat": stats.get("repeat_check"),
        }
        for s in STAGES:
            bf16_rows[s].append(diff(b16[s], f32[s]))
        row["bf16_action"] = diff(b16["output.action_executed"], f32["output.action_executed"])

        if args.obs and (args.obs / f"{name}.npz").exists():
            with np.load(args.obs / f"{name}.npz") as z:
                gt, n = torch.from_numpy(z["gt_actions"]), int(z["gt_action_count"])
            pred = f32["output.action_denormalized"][:n]
            row["vs_dataset"] = {
                "pos_rot_mae": float((pred[:, :6] - gt[:n, :6]).abs().mean()),
                "pos_rot_mae_first10": float((pred[:10, :6] - gt[:10, :6]).abs().mean()),
                "gripper_sign_agree": float((torch.sign(f32["output.action_executed"][:n, 6])
                                             == torch.sign(-(gt[:n, 6] * 2 - 1))).float().mean()),
                "dataset_pos_rot_mean_abs": float(gt[:n, :6].abs().mean()),
            }
        per_obs[name] = row

    print(f"{'stage':32s} {'bf16 vs fp32: rel max':>22s} {'rel median':>11s} {'cos min':>10s}")
    floor = {}
    for s in STAGES:
        rels = [r["rel"] for r in bf16_rows[s]]
        floor[s] = {"rel_max": max(rels), "rel_median": float(np.median(rels)), "cos_min": min(r["cos"] for r in bf16_rows[s])}
        print(f"{s:32s} {floor[s]['rel_max']:22.2e} {floor[s]['rel_median']:11.2e} {floor[s]['cos_min']:10.6f}")

    print(f"\n{'observation':14s} {'stream peak':>11s} {'tensor peak':>30s} {'mae':>7s} {'mae@10':>7s} {'|gt|':>6s} {'grip':>5s}  task")
    for name, r in per_obs.items():
        v = r.get("vs_dataset", {})
        peak, where = r["tensor_peak"]
        print(f"{name:14s} {r['stream_peak']:11.1f} {peak:10.1f} {where:>19s} "
              f"{v.get('pos_rot_mae', float('nan')):7.3f} {v.get('pos_rot_mae_first10', float('nan')):7.3f} "
              f"{v.get('dataset_pos_rot_mean_abs', float('nan')):6.3f} {v.get('gripper_sign_agree', float('nan')):5.2f}  {r['task'][:48]}")
    stream = max(r["stream_peak"] for r in per_obs.values())
    tensor = max(r["tensor_peak"][0] for r in per_obs.values())
    print(f"\nresidual stream peak {stream:.1f} ({stream / FP16_MAX:.2%} of fp16), any tensor {tensor:.1f} ({tensor / FP16_MAX:.2%})")
    repeats = [r["repeat"]["bit_identical"] for r in per_obs.values() if r["repeat"]]
    if repeats:
        print(f"repeat runs bit-identical: {sum(repeats)}/{len(repeats)}")

    if args.json:
        args.json.write_text(json.dumps({"bf16_floor": floor, "observations": per_obs,
                                         "stream_peak": stream, "tensor_peak": tensor}, indent=1))


if __name__ == "__main__":
    main()
