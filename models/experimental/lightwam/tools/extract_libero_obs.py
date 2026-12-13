"""Pick observations out of a LIBERO LeRobot v2.1 dataset as the .npz files dump_reference.py reads.

    ~/Documents/Light-WAM/.venv/bin/python -I models/experimental/lightwam/tools/extract_libero_obs.py \
        --dataset ~/Documents/Light-WAM/data/libero_mujoco3.3.2/libero_10_no_noops_lerobot \
        --out obs/ --tasks-per-suite 10 --frames 0 0.4 0.8

By default it takes the first episode of each task and, in each, the frames at the given positions:
an integer is a frame index, a fraction in (0, 1) a position along the episode. Each observation is
written as <out>/ep<episode>_f<frame>.npz, with a .png of both views side by side to check by eye.

The frames are the dataset's as stored, which is the orientation the model trained on and the one
LIBERO evaluation produces after get_libero_image() turns the simulator's images 180 degrees; no
flip is applied here. The videos are lossy, so these are reference inputs, not the simulator's own.

Each .npz holds:
    image, wrist_image   uint8 [H, W, 3]   observation.images.image, observation.images.wrist_image
    state                float32 [8]       observation.state, before normalization
    task                 str               the task description, without the prompt template
    gt_actions           float32 [32, 7]   the dataset's next 32 actions, the last one repeated
                                           past the episode's end (gt_action_count says how many are real)
    gt_action_count      int
    episode, frame       int
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import av
import numpy as np
import pandas as pd
from PIL import Image

IMAGE_KEYS = {"image": "observation.images.image", "wrist_image": "observation.images.wrist_image"}
STATE_KEY = "observation.state"
ACTION_KEY = "action"
ACTION_HORIZON = 32


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", type=Path, required=True, help="a LeRobot v2.1 suite directory")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--episodes", type=int, nargs="*", help="episode indices; default: first episode per task")
    p.add_argument("--tasks-per-suite", type=int, default=10, help="with the default, how many tasks to cover")
    p.add_argument("--frames", type=float, nargs="+", default=[0, 0.4, 0.8],
                   help="frame indices (integers) or positions along the episode (fractions in (0, 1))")
    return p.parse_args()


def read_jsonl(path: Path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_meta(root: Path):
    info = json.loads((root / "meta/info.json").read_text())
    if info.get("codebase_version") != "v2.1":
        raise SystemExit(f"expected a LeRobot v2.1 dataset, got {info.get('codebase_version')}")
    for key in [*IMAGE_KEYS.values(), STATE_KEY, ACTION_KEY]:
        if key not in info["features"]:
            raise SystemExit(f"{root} has no feature {key}")
    tasks = {t["task_index"]: t["task"] for t in read_jsonl(root / "meta/tasks.jsonl")}
    episodes = {e["episode_index"]: e for e in read_jsonl(root / "meta/episodes.jsonl")}
    return info, tasks, episodes


def pick_episodes(args, tasks, episodes):
    if args.episodes:
        return args.episodes
    picked, seen = [], set()
    for index in sorted(episodes):
        task = episodes[index]["tasks"][0]
        if task not in seen:
            seen.add(task)
            picked.append(index)
        if len(picked) == args.tasks_per_suite:
            break
    return picked


def frame_indices(spec, length):
    out = []
    for value in spec:
        index = int(round(value * (length - 1))) if 0 < value < 1 else int(value)
        if not 0 <= index < length:
            raise SystemExit(f"frame {value} is outside an episode of {length} frames")
        out.append(index)
    return sorted(set(out))


def decode_frames(path: Path, wanted: list[int]) -> dict[int, np.ndarray]:
    """The wanted frames of an mp4, by decode order; v2.1 stores one video per episode from frame 0."""
    out, last = {}, max(wanted)
    with av.open(str(path)) as container:
        for i, frame in enumerate(container.decode(video=0)):
            if i in wanted:
                out[i] = frame.to_ndarray(format="rgb24")
            if i >= last:
                break
    missing = set(wanted) - set(out)
    if missing:
        raise SystemExit(f"{path} ended before frames {sorted(missing)}")
    return out


def main():
    args = parse_args()
    info, tasks, episodes = load_meta(args.dataset)
    args.out.mkdir(parents=True, exist_ok=True)
    chunk_size = int(info["chunks_size"])

    for episode in pick_episodes(args, tasks, episodes):
        chunk = episode // chunk_size
        table = pd.read_parquet(args.dataset / info["data_path"].format(episode_chunk=chunk, episode_index=episode))
        table = table.sort_values("frame_index").reset_index(drop=True)
        assert (table["frame_index"].to_numpy() == np.arange(len(table))).all(), "frame_index has gaps"
        task = tasks[int(table["task_index"].iloc[0])]
        wanted = frame_indices(args.frames, len(table))

        views = {
            name: decode_frames(
                args.dataset / info["video_path"].format(episode_chunk=chunk, video_key=key, episode_index=episode),
                wanted,
            )
            for name, key in IMAGE_KEYS.items()
        }
        actions = np.stack(table[ACTION_KEY].to_numpy()).astype(np.float32)

        for frame in wanted:
            chunk_actions = actions[frame : frame + ACTION_HORIZON]
            count = len(chunk_actions)
            if count < ACTION_HORIZON:
                chunk_actions = np.concatenate([chunk_actions, np.repeat(chunk_actions[-1:], ACTION_HORIZON - count, 0)])
            name = f"ep{episode:03d}_f{frame:04d}"
            np.savez(
                args.out / f"{name}.npz",
                image=views["image"][frame],
                wrist_image=views["wrist_image"][frame],
                state=np.asarray(table[STATE_KEY].iloc[frame], dtype=np.float32),
                task=np.array(task),
                gt_actions=chunk_actions,
                gt_action_count=np.array(count),
                episode=np.array(episode),
                frame=np.array(frame),
            )
            Image.fromarray(np.concatenate([views["image"][frame], views["wrist_image"][frame]], axis=1)).save(
                args.out / f"{name}.png"
            )
            print(f"{name}: task={task!r} state={np.round(table[STATE_KEY].iloc[frame], 3).tolist()}")


if __name__ == "__main__":
    main()
