#!/usr/bin/env python
"""
Convert SLEAP predictions (.slp) into the CSV format that BehaviorScreen reads.

BehaviorScreen was written for Lightning Pose: it looks in <experiment>/lightning_pose/
for one CSV per fish video, with the same name as the video. This script writes
those CSVs from a SLEAP predictions file, so megabouts.py and plot.py work unchanged.

Run it with the Python that comes with SLEAP (it already contains sleap_io):

    $(uv tool dir)/sleap/bin/python slp_to_lp.py <predictions.slp> <experiment_folder>

One .slp can hold several videos: each video that has predictions gets its own CSV.

What it does to the data:
  - writes exactly one row per video frame;
  - fills frames or points without a prediction by linear interpolation, because
    Megabouts does not accept missing values;
  - gives interpolated points likelihood = 0, so they can be found later;
  - with --min-score, also treats points below that score as missing.

At the end it prints a report per video. Read it: a long gap means the fish was
lost for a while, and the interpolated stretch is invented data.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import sleap_io as sio

REQUIRED_NODES = ["Head", "Swim_Bladder"] + [f"Tail_{i}" for i in range(9)]
SCORER = "heatmap_tracker"  # load_lightning_pose() selects this exact name


def n_video_frames(video, last_predicted_frame: int) -> tuple[int, bool]:
    """Frames in the video. The bool is False if the video could not be read."""
    try:
        shape = video.shape
    except Exception:
        shape = None
    if shape is not None and shape[0] is not None:
        return int(shape[0]), True
    return last_predicted_frame + 1, False


def longest_run(mask: np.ndarray) -> int:
    """Length of the longest stretch of True values."""
    if not mask.any():
        return 0
    padded = np.concatenate([[False], mask, [False]]).astype(int)
    edges = np.flatnonzero(np.diff(padded))
    return int((edges[1::2] - edges[0::2]).max())


def tracking_rows(root: Path, stem: str) -> int | None:
    """Rows in the ZebVR tracking file of this fish, if it can be found."""
    path = root / "results" / f"tracking_{stem}.csv"
    if not path.exists():
        return None
    with open(path, "rb") as fp:
        return sum(1 for _ in fp) - 1


def convert_video(labels, video, root: Path, output_dir: Path, min_score: float) -> None:
    stem = Path(video.filename).stem
    node_names = [node.name for node in labels.skeleton.nodes]

    frames_with_data = [lf.frame_idx for lf in labels.find(video)]
    if not frames_with_data:
        print(f"{stem}: no predictions, skipped")
        return

    tracks = labels.numpy(
        video=video, untracked=True, return_confidence=True, user_instances=False
    )
    # shape: (frames, instances, nodes, x/y/score)
    if tracks.shape[1] == 0:
        print(f"{stem}: no predicted instances, skipped")
        return
    if tracks.shape[1] > 1:
        print(f"{stem}: WARNING up to {tracks.shape[1]} instances in a frame, keeping the first")
    points = tracks[:, 0, :, :]

    n_frames, video_readable = n_video_frames(video, max(frames_with_data))
    if points.shape[0] < n_frames:
        pad = np.full((n_frames - points.shape[0], *points.shape[1:]), np.nan)
        points = np.concatenate([points, pad], axis=0)
    points = points[:n_frames]

    no_prediction = np.isnan(points[:, :, :2]).any(axis=2)
    low_score = points[:, :, 2] < min_score
    missing = no_prediction | low_score
    n_low_score = int((low_score & ~no_prediction).sum())

    data = {}
    for n, name in enumerate(node_names):
        x = pd.Series(np.where(missing[:, n], np.nan, points[:, n, 0]))
        y = pd.Series(np.where(missing[:, n], np.nan, points[:, n, 1]))
        score = np.where(missing[:, n], 0.0, points[:, n, 2])
        data[(SCORER, name, "x")] = x.interpolate(limit_direction="both").to_numpy()
        data[(SCORER, name, "y")] = y.interpolate(limit_direction="both").to_numpy()
        data[(SCORER, name, "likelihood")] = np.nan_to_num(score)

    table = pd.DataFrame(data)
    table.columns = pd.MultiIndex.from_tuples(
        table.columns, names=["scorer", "bodyparts", "coords"]
    )
    output_csv = output_dir / f"{stem}.csv"
    table.to_csv(output_csv)

    frame_missing = missing[:, [node_names.index(n) for n in REQUIRED_NODES]].any(axis=1)
    frame_empty = no_prediction.all(axis=1)
    print(f"\n{stem}")
    print(f"  written: {output_csv}")
    print(f"  rows: {n_frames}")
    if not video_readable:
        print("  WARNING video not found: rows stop at the last predicted frame")
    print(
        f"  frames with no fish found: {int(frame_empty.sum())} "
        f"({frame_empty.mean():.2%}), longest stretch {longest_run(frame_empty)} frames"
    )
    print(
        f"  frames with at least one interpolated point: {int(frame_missing.sum())} "
        f"({frame_missing.mean():.2%}), longest stretch {longest_run(frame_missing)} frames"
    )
    if min_score > 0:
        print(f"  points below --min-score: {n_low_score}")
    expected = tracking_rows(root, stem)
    if expected is None:
        print("  tracking file not found, frame count not checked")
    elif abs(expected - n_frames) > 1:
        print(f"  WARNING tracking file has {expected} rows, video has {n_frames}: check alignment")
    else:
        print(f"  frame count matches the tracking file ({expected} rows)")


def main() -> None:
    parser = argparse.ArgumentParser(description="SLEAP .slp to BehaviorScreen CSV")
    parser.add_argument("slp", type=Path, help="SLEAP predictions file (.slp)")
    parser.add_argument("root", type=Path, help="Experiment folder (contains results/)")
    parser.add_argument(
        "--output", default="lightning_pose", help="Subfolder for the CSVs (default: lightning_pose)"
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.0,
        help="Treat points with a lower score as missing (default: 0, keep all)",
    )
    args = parser.parse_args()

    labels = sio.load_file(str(args.slp))

    node_names = [node.name for node in labels.skeleton.nodes]
    absent = [name for name in REQUIRED_NODES if name not in node_names]
    if absent:
        raise SystemExit(f"The skeleton lacks these points, needed by the pipeline: {absent}")

    output_dir = args.root / args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    for video in labels.videos:
        convert_video(labels, video, args.root, output_dir, args.min_score)


if __name__ == "__main__":
    main()
