"""End-to-end test of the orchestration on a synthetic experiment.

Real parts: zvp itself, scripts/slp_to_lp.py (on real .slp files written with sleap_io),
the qc step. Stand-ins: BehaviorScreen (a tiny fake with the same command line) and
sleap-nn (writes a .slp with a chosen fraction of missing frames). It checks that files
flow between steps, that skipping/overwriting works and that bad fish are excluded.

Run with a Python that has pandas, pyyaml and sleap_io:

    python tests/test_synthetic.py
"""

import json
import re
import shutil
import os
import stat
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
PY = sys.executable
N_FRAMES = 600

RECORDINGS = {
    # metadata stem: {fish id: fraction of frames with no prediction}
    # the first one crosses a minute: video and stimulus names end up in 10h32min
    "00_08dpf_WTfed1_Thu_17_Dec_2026_10h31min59sec": {0: 0.05, 1: 0.60},
    "01_08dpf_WTunfed1_Thu_17_Dec_2026_11h10min40sec": {0: 0.10, 1: 0.20},
}


def shifted(meta_stem: str, seconds: int) -> str:
    """ZebVR writes video, tracking and stimuli a few seconds after the metadata."""
    pre, t = meta_stem.rsplit("_", 1)
    h, rest = t.split("h"); m, rest = rest.split("min"); sec = int(rest[:-3])
    total = int(h) * 3600 + int(m) * 60 + sec + seconds
    return f"{pre}_{total // 3600:02d}h{total % 3600 // 60:02d}min{total % 60:02d}sec"


def video_stem(meta_stem: str) -> str:
    return shifted(meta_stem, 1)


FAKE_EXPORT = '''
import argparse, json, shutil, sys
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("root", type=Path)
ap.add_argument("--quality"); ap.add_argument("--overwrite", action="store_true")
for o in ["--metadata", "--stimuli", "--tracking", "--temperature", "--video", "--video-timestamp", "--results"]:
    ap.add_argument(o)
a = ap.parse_args()
# like BehaviorScreen: pose CSVs are looked for in the root, and a timestamp CSV there crashes it
if list(a.root.glob("[0-9]*.csv")):
    raise SystemExit("KeyError: 'heatmap_tracker' (timestamp CSV in the root read as pose CSV)")
data, video = a.root / a.metadata, a.root / a.video
res = a.root / (a.results or "results"); res.mkdir(exist_ok=True)
for meta in sorted(data.glob("*.metadata")):
    n = len(json.loads(meta.read_text())["data"]["identity"]["ROIs"])
    pre = meta.stem.rsplit("_", 1)[0]
    vid = next(video.glob(pre + "_*.mp4"))
    stim = next(data.glob("stim_" + pre + "_*.json"))
    trk = next(data.glob("tracking_" + pre + "_*.csv"))
    for i in range(n):
        for src, dst in [(meta, f"{meta.stem}_fish_{i}.metadata"),
                         (stim, f"{stim.stem}_fish_{i}.json"),
                         (trk, f"{trk.stem}_fish_{i}.csv"),
                         (vid, f"{vid.stem}_fish_{i}.mp4"),
                         (vid.with_suffix(".csv"), f"{vid.stem}_fish_{i}.csv")]:
            if a.overwrite or not (res / dst).exists():
                shutil.copy(src, res / dst)
print("fake export done")
'''

FAKE_MEGABOUTS = '''
import argparse, re
from pathlib import Path
import pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("root", type=Path)
for o in ["--metadata", "--stimuli", "--tracking", "--lightning-pose", "--video", "--video-timestamp"]:
    ap.add_argument(o)
ap.add_argument("--cpu", action="store_true")
a = ap.parse_args()
rows = []
key = lambda stem: (stem.split("_")[0], stem.rsplit("_", 1)[1])  # recording number, fish
lp = {key(p.stem): p for p in (a.root / a.lightning_pose).glob("*.csv")}
for meta in sorted((a.root / a.metadata).glob("*.metadata")):
    k = key(meta.stem)
    if k not in lp:
        raise SystemExit(f"no pose CSV for {meta.name}")
    n = len(pd.read_csv(lp[k], header=[0, 1, 2], index_col=0))
    rows += [{"file": meta.stem, "category": 1, "sign": 1, "proba": 0.9, "n_frames": n}] * 3
pd.DataFrame(rows).to_csv(a.root / "bouts.csv", index=False)
print("fake megabouts:", len(rows), "bouts")
'''

FAKE_SLEAP_NN = '''#!{py}
import argparse, re, sys
import numpy as np
import sleap_io as sio
ap = argparse.ArgumentParser(); ap.add_argument("command")
ap.add_argument("--data_path"); ap.add_argument("--model_paths", action="append")
ap.add_argument("--max_instances"); ap.add_argument("--device"); ap.add_argument("-o")
a = ap.parse_args()
missing = {missing}
key = re.search(r"(\\d\\d)_08dpf.*(fish_\\d+)", a.data_path)
frac = missing[key[1] + key[2]]
nodes = ["Head", "Swim_Bladder"] + [f"Tail_{{i}}" for i in range(10)]
skel = sio.Skeleton(nodes)
video = sio.Video(filename=a.data_path, open_backend=False)
rng = np.random.default_rng(0)
frames = []
for f in range({n}):
    if rng.random() < frac:
        continue
    pts = np.column_stack([np.linspace(10, 40, 12) + f * 0.01, np.full(12, 20.0)])
    inst = sio.PredictedInstance.from_numpy(pts, skeleton=skel, point_scores=np.full(12, 0.9), score=0.9)
    frames.append(sio.LabeledFrame(video=video, frame_idx=f, instances=[inst]))
sio.save_slp(sio.Labels(labeled_frames=frames, videos=[video], skeletons=[skel]), a.o)
print("fake sleap-nn wrote", a.o)
'''


def write(path: Path, text: str, executable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text))
    if executable:
        path.chmod(path.stat().st_mode | stat.S_IEXEC)


def make_world(tmp: Path, flat: bool = False) -> tuple[Path, Path]:
    # fake BehaviorScreen clone, committed so the commit check can run
    bs = tmp / "BehaviorScreen"
    write(bs / "BehaviorScreen" / "__init__.py", "")
    write(bs / "BehaviorScreen" / "export.py", FAKE_EXPORT)
    write(bs / "BehaviorScreen" / "megabouts.py", FAKE_MEGABOUTS)
    git = ["git", "-C", str(bs), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(git[:3] + ["init", "-q"], check=True)
    subprocess.run(git + ["add", "."], check=True)
    subprocess.run(git + ["commit", "-qm", "fake"], check=True)
    commit = subprocess.run(git[:3] + ["rev-parse", "HEAD"], capture_output=True, text=True).stdout[:7]

    missing = {f"{stem[:2]}fish_{i}": frac for stem, fish in RECORDINGS.items() for i, frac in fish.items()}
    write(tmp / "bin" / "sleap-nn", FAKE_SLEAP_NN.format(py=PY, missing=missing, n=N_FRAMES), executable=True)
    models = [tmp / "models" / "centroid", tmp / "models" / "centered"]
    for m in models:
        m.mkdir(parents=True)
        (m / "best.ckpt").touch()

    # raw experiment as written by ZebVR: all files in one folder (flat) or in data/ + video/
    exp = tmp / "zebvr_raw" / ("flat_test" if flat else "feeding_state_test")
    data = exp if flat else exp / "data"
    video = exp if flat else exp / "video"
    for stem, fish in RECORDINGS.items():
        write(data / f"{stem}.metadata",
              json.dumps({"__array_dir__": f"{stem}_arrays", "data": {"identity": {"ROIs": [[0, 0, 10, 10]] * len(fish)}}}))
        (data / f"{stem}_arrays").mkdir()
        write(data / f"stim_{shifted(stem, 8)}.json", "{}\n")
        write(data / f"tracking_{shifted(stem, 5)}.csv", "index,x\n" + "".join(f"{i},0\n" for i in range(N_FRAMES)))
        write(video / f"{video_stem(stem)}.mp4", "not a real video")
        write(video / f"{video_stem(stem)}.csv", "timestamp\n0\n")

    cfg = tmp / "config.yaml"
    write(cfg, f"""
        behaviorscreen: {{dir: {bs}, commit: "{commit}"}}
        sleap: {{python: {PY}, nn: {tmp / 'bin' / 'sleap-nn'}, models: [{models[0]}, {models[1]}]}}
        qc: {{max_interpolated_pct: 40}}
    """)
    return exp, cfg


def zvp(*args) -> subprocess.CompletedProcess:
    r = subprocess.run([PY, "-m", "zvp", *map(str, args)], cwd=REPO, capture_output=True, text=True)
    return r


def main() -> None:
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        exp, cfg = make_world(tmp)

        r = zvp(exp, "-c", cfg, "--dry-run")
        assert r.returncode == 0, r.stdout + r.stderr
        assert "sleap-nn" in r.stdout and not (exp / "results").exists()
        print("ok  dry run prints commands and writes nothing")

        r = zvp(exp, "-c", cfg)
        assert r.returncode == 0, r.stdout + r.stderr
        out = exp / "preprocessed"
        qc = pd.read_csv(out / "qc_report.csv").set_index("fish")
        assert len(qc) == 4, qc
        bad = [f for f in qc.index if f.startswith("00_") and f.endswith("fish_1")]
        assert qc.loc[bad, "excluded"].all() and qc["excluded"].sum() == 1, qc
        assert qc["metadata_found"].all(), qc
        bouts = pd.read_csv(out / "bouts.csv")
        assert bouts["file"].nunique() == 3 and (bouts["n_frames"] == N_FRAMES).all(), bouts
        info = json.loads((out / "run_info.json").read_text())
        assert info["behaviorscreen_commit"] and len(info["sleap_models"]) == 2
        assert len(list((exp / "zvp" / "lightning_pose").glob("*.csv"))) == 3
        assert not list((exp / "predictions").glob("*.partial.slp"))
        assert len(list((exp / "results").glob("*.metadata"))) == 4  # qc does not touch results/
        assert not (exp / "zvp" / "raw" / "results").exists()
        assert len(list((exp / "predictions").glob("*.slp"))) == 4
        print("ok  full run: 4 fish, 1 excluded (>40% interpolated), 3 in bouts.csv")

        r = zvp(exp, "-c", cfg, "-s", "pose")
        assert r.stdout.count("exists, skipped") == 4, r.stdout
        print("ok  rerun skips existing predictions")

        r = zvp(exp, "-c", cfg, "-s", "convert-collect")
        assert r.returncode == 0, r.stdout + r.stderr
        assert pd.read_csv(out / "qc_report.csv")["excluded"].sum() == 1
        print("ok  qc rerun gives the same exclusion")

        cfg.write_text(cfg.read_text().replace("max_interpolated_pct: 40", "max_interpolated_pct: 70"))
        r = zvp(exp, "-c", cfg, "-s", "qc-collect")
        assert pd.read_csv(out / "qc_report.csv")["excluded"].sum() == 0
        assert pd.read_csv(out / "bouts.csv")["file"].nunique() == 4
        print("ok  raising the limit brings the excluded fish back")

        cfg.write_text(re.sub(r"commit: \"\w+\"", "commit: \"0000001\"", cfg.read_text()))
        r = zvp(exp, "-c", cfg, "-s", "megabouts")
        assert r.returncode == 1 and "commit" in r.stderr, r.stderr
        print("ok  wrong BehaviorScreen commit stops the run")

    with tempfile.TemporaryDirectory() as d:
        exp, cfg = make_world(Path(d), flat=True)
        r = zvp(exp, "-c", cfg)
        assert r.returncode == 0, r.stdout + r.stderr
        assert pd.read_csv(exp / "preprocessed" / "bouts.csv")["file"].nunique() == 3
        print("ok  flat raw folder (no data/ and video/) works too")

    from zvp.pipeline import network_mount
    mounts = ("/dev/nvme0n1p2 / ext4 rw 0 0\n"
              "//nas/datastore_baier_group$ /home/u/shares/datastore_baier_group\\044 cifs rw 0 0\n")
    assert network_mount(Path("/home/u/shares/datastore_baier_group$/models/x"), mounts) == "cifs"
    assert network_mount(Path("/home/u/sleap_models/x"), mounts) is None
    print("ok  model folders on the NAS share are recognised")

    print("\nall tests passed")


if __name__ == "__main__":
    main()
